import math
import os
import sys
import time
import torch
import triton
import triton.language as tl

# add xordist/ itself, never flash-attention/: its top-level flash_attn/ source tree
# would shadow the (uninstalled) flash_attn package that xformers probes for
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "xordist"))
from mask_merge import pack_mask, _xor_dist_windowed_kernel, _nn_chain_ext, consecutive_merge
from blocksparse_attn_fa3 import fa3_fmha_attn_blocksparse, _fa3_dense_attn


_PROFILE_FGBLOCKSPARSE_FA3 = (
    os.environ.get("FGBLOCKSPARSE_FA3_PROFILE", "0") == "1"
    or os.environ.get("LTX_TRITON_PROFILE", "0") == "1"
)


def _profile_start(device: torch.device):
    if not _PROFILE_FGBLOCKSPARSE_FA3:
        return None
    torch.cuda.synchronize(device)
    return time.perf_counter()


def _profile_elapsed_ms(device: torch.device, start) -> float:
    if start is None:
        return 0.0
    torch.cuda.synchronize(device)
    return (time.perf_counter() - start) * 1000.0


def _keep_merge_to_128(keep: torch.Tensor, q_blocksz: int, Sq: int) -> torch.Tensor:
    """OR every (128//q_blocksz) consecutive fg-block rows → [B,H,n_q_128,n_k]."""
    if q_blocksz == 128:
        return keep
    B, H, n_q, n_k = keep.shape
    cs = 128 // q_blocksz
    n_q_128 = triton.cdiv(Sq, 128)
    keep_bool = keep.bool()
    pad = n_q_128 * cs - n_q
    if pad > 0:
        keep_bool = torch.cat([keep_bool, keep_bool.new_zeros(B, H, pad, n_k)], dim=2)
    return consecutive_merge(keep_bool, cs).reshape(B, H, n_q_128, n_k).to(keep.dtype)


def compute_fg_order(
    keep: torch.Tensor, cluster_size: int, Sq: int, k: int = 32
) -> tuple[torch.Tensor, torch.Tensor]:
    """OFFLINE — per-(b,h) NN-chain reordering of fg q-blocks by XOR-distance similarity.

    Returns (order, inv_order) each [B, H, N_padded] where N_padded = ceil(Sq/128)*cluster_size.
    Cache these; do not call in the forward-pass hot path.
    """
    B, H, N, n_k = keep.shape
    N_padded = triton.cdiv(Sq, 128) * cluster_size
    BH = B * H
    device = keep.device

    keep_bool = keep.bool()
    if N_padded > N:
        keep_bool = torch.cat([keep_bool, keep_bool.new_zeros(B, H, N_padded - N, n_k)], dim=2)
    flat = keep_bool.reshape(BH, N_padded, n_k)

    local_sort  = flat.sum(-1).argsort(dim=-1)
    sorted_flat = flat.gather(1, local_sort.unsqueeze(-1).expand(BH, N_padded, n_k))

    packed = pack_mask(sorted_flat.reshape(BH * N_padded, n_k).contiguous())
    W_bits = packed.shape[1]
    BW     = 128
    W_kern = math.ceil(N_padded / BW) * BW
    if W_kern != N_padded:
        p = packed.reshape(BH, N_padded, W_bits)
        packed = torch.cat([p, p.new_zeros(BH, W_kern - N_padded, W_bits)], dim=1).reshape(BH * W_kern, W_bits)

    dist = torch.empty(BH * W_kern, W_kern, dtype=torch.int32, device=device)
    _xor_dist_windowed_kernel[(BH, W_kern // BW, W_kern // BW)](packed, dist, BH * W_kern, W_kern, W_bits, BW)

    dist_w = dist.reshape(BH, W_kern, W_kern)
    dist_w.diagonal(dim1=1, dim2=2).fill_(n_k + 1)
    if W_kern > N_padded:
        dist_w[:, N_padded:, :] = dist_w[:, :, N_padded:] = n_k + 1

    k_cur = min(k, N_padded - 1)
    _, bl = torch.topk(dist_w[:, :N_padded, :].reshape(BH * N_padded, W_kern), k=k_cur, largest=False)
    bl_bh = bl.clamp(max=N_padded - 1).to(torch.int32).reshape(BH, N_padded, k_cur)

    # Single transfer each way; all BH chains run in parallel via OpenMP.
    nn_orders = _nn_chain_ext.nn_chain_cpu_batched(bl_bh.cpu()).to(device)

    order = local_sort.gather(1, nn_orders)
    inv   = torch.empty_like(order)
    inv.scatter_(1, order, torch.arange(N_padded, device=device).unsqueeze(0).expand(BH, -1))
    return order.reshape(B, H, N_padded), inv.reshape(B, H, N_padded)


def _apply_fg_order(keep: torch.Tensor, order: torch.Tensor, cluster_size: int) -> torch.Tensor:
    """ONLINE — gather keep in order and OR-merge into 128-token tiles → [B,H,n_q_128,n_k]."""
    B, H, N, n_k = keep.shape
    N_padded = order.shape[-1]
    keep_bool = keep.bool()
    if N_padded > N:
        keep_bool = torch.cat([keep_bool, keep_bool.new_zeros(B, H, N_padded - N, n_k)], dim=2)
    order_i64 = order if order.dtype == torch.int64 else order.long()
    reordered = keep_bool.gather(2, order_i64.unsqueeze(-1).expand(B, H, N_padded, n_k))
    return reordered.reshape(B, H, N_padded // cluster_size, cluster_size, n_k).any(dim=3).to(keep.dtype)


@triton.jit
def _fg_gather_q_kernel(
    Q, ORDER, OUT,
    Sq: tl.constexpr,
    D: tl.constexpr,
    q_blocksz: tl.constexpr,
    N_ORDER: tl.constexpr,
    stride_qb: tl.constexpr, stride_qh: tl.constexpr, stride_qs: tl.constexpr, stride_qd: tl.constexpr,
    stride_ob: tl.constexpr, stride_oh: tl.constexpr, stride_os: tl.constexpr, stride_od: tl.constexpr,
    stride_rb: tl.constexpr, stride_rh: tl.constexpr, stride_rn: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    m0 = tl.program_id(2) * BLOCK_M

    offs_m = m0 + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    fg_slot = offs_m // q_blocksz
    fg_off = offs_m - fg_slot * q_blocksz
    order = tl.load(
        ORDER + b * stride_rb + h * stride_rh + fg_slot * stride_rn,
        mask=fg_slot < N_ORDER,
        other=0,
    )
    q_pos = order * q_blocksz + fg_off
    valid_q = (offs_m < N_ORDER * q_blocksz) & (q_pos < Sq)
    x = tl.load(
        Q + b * stride_qb + h * stride_qh + q_pos[:, None] * stride_qs + offs_d[None, :] * stride_qd,
        mask=valid_q[:, None] & (offs_d[None, :] < D),
        other=0.0,
    )
    tl.store(
        OUT + b * stride_ob + h * stride_oh + offs_m[:, None] * stride_os + offs_d[None, :] * stride_od,
        x,
        mask=(offs_m[:, None] < N_ORDER * q_blocksz) & (offs_d[None, :] < D),
    )


@triton.jit
def _fg_scatter_q_kernel(
    OUT_ORDERED, INV_ORDER, OUT,
    Sq: tl.constexpr,
    Sq_out: tl.constexpr,
    D: tl.constexpr,
    q_blocksz: tl.constexpr,
    N_ORDER: tl.constexpr,
    stride_ib: tl.constexpr, stride_ih: tl.constexpr, stride_is: tl.constexpr, stride_id: tl.constexpr,
    stride_ob: tl.constexpr, stride_oh: tl.constexpr, stride_os: tl.constexpr, stride_od: tl.constexpr,
    stride_rb: tl.constexpr, stride_rh: tl.constexpr, stride_rn: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    m0 = tl.program_id(2) * BLOCK_M

    offs_m = m0 + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    fg_slot = offs_m // q_blocksz
    fg_off = offs_m - fg_slot * q_blocksz
    inv = tl.load(
        INV_ORDER + b * stride_rb + h * stride_rh + fg_slot * stride_rn,
        mask=fg_slot < N_ORDER,
        other=0,
    )
    in_pos = inv * q_blocksz + fg_off
    valid = (offs_m < Sq) & (in_pos < Sq_out)
    x = tl.load(
        OUT_ORDERED + b * stride_ib + h * stride_ih + in_pos[:, None] * stride_is + offs_d[None, :] * stride_id,
        mask=valid[:, None] & (offs_d[None, :] < D),
        other=0.0,
    )
    tl.store(
        OUT + b * stride_ob + h * stride_oh + offs_m[:, None] * stride_os + offs_d[None, :] * stride_od,
        x,
        mask=valid[:, None] & (offs_d[None, :] < D),
    )


def _gather_fg_blocks(query: torch.Tensor, order: torch.Tensor, q_blocksz: int) -> torch.Tensor:
    """Gather query tokens in fg-block order → [B,H,N_padded*q_blocksz,D]."""
    B, H, Sq, D = query.shape
    Sq_out = order.shape[-1] * q_blocksz
    out = torch.empty(B, H, Sq_out, D, device=query.device, dtype=query.dtype)
    order_i32 = order.to(torch.int32) if order.dtype != torch.int32 else order
    BLOCK_M = 32
    BLOCK_D = triton.next_power_of_2(D)
    _fg_gather_q_kernel[(B, H, triton.cdiv(Sq_out, BLOCK_M))](
        query, order_i32, out,
        Sq, D, q_blocksz, order.shape[-1],
        query.stride(0), query.stride(1), query.stride(2), query.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        order_i32.stride(0), order_i32.stride(1), order_i32.stride(2),
        BLOCK_M=BLOCK_M,
        BLOCK_D=BLOCK_D,
        num_warps=max(1, min(8, BLOCK_D // 32)),
    )
    return out


def _scatter_fg_blocks(out: torch.Tensor, inv_order: torch.Tensor, q_blocksz: int, Sq: int) -> torch.Tensor:
    """Inverse of _gather_fg_blocks; trims result to Sq."""
    B, H, Sq_out, D = out.shape
    out_orig = torch.empty(B, H, Sq, D, device=out.device, dtype=out.dtype)
    inv_i32 = inv_order.to(torch.int32) if inv_order.dtype != torch.int32 else inv_order
    BLOCK_M = 32
    BLOCK_D = triton.next_power_of_2(D)
    _fg_scatter_q_kernel[(B, H, triton.cdiv(Sq, BLOCK_M))](
        out, inv_i32, out_orig,
        Sq, Sq_out, D, q_blocksz, inv_order.shape[-1],
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        out_orig.stride(0), out_orig.stride(1), out_orig.stride(2), out_orig.stride(3),
        inv_i32.stride(0), inv_i32.stride(1), inv_i32.stride(2),
        BLOCK_M=BLOCK_M,
        BLOCK_D=BLOCK_D,
        num_warps=max(1, min(8, BLOCK_D // 32)),
    )
    return out_orig


def _gather_fg_blocks_torch(query: torch.Tensor, order: torch.Tensor, q_blocksz: int) -> torch.Tensor:
    """Reference implementation for tests/debugging."""
    B, H, Sq, D = query.shape
    Sq_out = order.shape[-1] * q_blocksz
    if Sq_out > Sq:
        query = torch.cat([query, query.new_zeros(B, H, Sq_out - Sq, D)], dim=2)
    offs = torch.arange(q_blocksz, device=query.device, dtype=torch.int64)
    idx  = (order.long().unsqueeze(-1) * q_blocksz + offs).reshape(B, H, Sq_out)
    return query.gather(2, idx.unsqueeze(-1).expand(B, H, Sq_out, D))


def _scatter_fg_blocks_torch(out: torch.Tensor, inv_order: torch.Tensor, q_blocksz: int, Sq: int) -> torch.Tensor:
    """Reference implementation for tests/debugging."""
    B, H, Sq_out, D = out.shape
    offs = torch.arange(q_blocksz, device=out.device, dtype=torch.int64)
    idx  = (inv_order.long().unsqueeze(-1) * q_blocksz + offs).reshape(B, H, Sq_out)
    return out.gather(2, idx.unsqueeze(-1).expand(B, H, Sq_out, D))[:, :, :Sq, :]


def fa3_fmha_attn_fgblocksparse(
    query, key, value, keep, *,
    sm_scale=None, causal=False, q_blocksz=128, k_blocksz=16,
    reorder_q_blocks=False, schedule_q_blocks=False,
    merge_strategy="consecutive",
    fg_order=None, fg_inv_order=None, windowed_k=32,
):
    """FG-block-sparse FA3 attention.  q_blocksz ∈ {16,32,64,128}.

    merge_strategy="consecutive": spatial OR-merge, fully online.
    merge_strategy="windowed":    reorder q-blocks by similarity (OFFLINE via compute_fg_order),
                                  then apply order online.  Pass fg_order/fg_inv_order.
                                  Requires causal=False.
    """
    assert q_blocksz in (16, 32, 64, 128)
    _, _, Sq, _ = query.shape

    if q_blocksz == 128 or merge_strategy == "consecutive":
        profile_start = _profile_start(query.device)
        keep_128 = _keep_merge_to_128(keep, q_blocksz, Sq)
        merge_ms = _profile_elapsed_ms(query.device, profile_start)
        if _PROFILE_FGBLOCKSPARSE_FA3:
            print(
                "[fgblocksparse_fa3_profile] "
                f"merge_strategy={merge_strategy} "
                f"fg_to_128_merge={merge_ms:.3f} ms "
                f"fg_density={keep.to(torch.float).mean().item():.6f} "
                f"merged_density={keep_128.to(torch.float).mean().item():.6f}"
            )
        return fa3_fmha_attn_blocksparse(
            query, key, value, keep_128,
            sm_scale=sm_scale, causal=causal, q_blocksz=128, k_blocksz=k_blocksz,
            reorder_q_blocks=reorder_q_blocks, schedule_q_blocks=schedule_q_blocks,
        )

    assert not causal, "merge_strategy='windowed' requires causal=False"
    cs = 128 // q_blocksz
    if fg_order is None:
        profile_start = _profile_start(query.device)
        fg_order, fg_inv_order = compute_fg_order(keep, cs, Sq, k=windowed_k)
        order_ms = _profile_elapsed_ms(query.device, profile_start)
    else:
        order_ms = 0.0
    profile_start = _profile_start(query.device)
    query_ordered = _gather_fg_blocks(query, fg_order, q_blocksz)
    gather_ms = _profile_elapsed_ms(query.device, profile_start)
    profile_start = _profile_start(query.device)
    keep_128 = _apply_fg_order(keep, fg_order, cs)
    merge_ms = _profile_elapsed_ms(query.device, profile_start)
    out = fa3_fmha_attn_blocksparse(
        query_ordered, key, value,
        keep_128,
        sm_scale=sm_scale, causal=False, q_blocksz=128, k_blocksz=k_blocksz,
        reorder_q_blocks=reorder_q_blocks, schedule_q_blocks=schedule_q_blocks,
        output_contiguous=False,
    )
    profile_start = _profile_start(query.device)
    out = _scatter_fg_blocks(out, fg_inv_order, q_blocksz, Sq)
    scatter_ms = _profile_elapsed_ms(query.device, profile_start)
    if _PROFILE_FGBLOCKSPARSE_FA3:
        print(
            "[fgblocksparse_fa3_profile] "
            f"merge_strategy={merge_strategy} "
            f"compute_order={order_ms:.3f} ms "
            f"gather_q={gather_ms:.3f} ms "
            f"fg_to_128_merge={merge_ms:.3f} ms "
            f"scatter_q={scatter_ms:.3f} ms "
            f"fg_density={keep.to(torch.float).mean().item():.6f} "
            f"merged_density={keep_128.to(torch.float).mean().item():.6f}"
        )
    return out


# ── test helpers ──────────────────────────────────────────────────────────────

def _ref(q, k, v, bias=None):
    s = 1.0 / math.sqrt(q.shape[-1])
    w = torch.einsum("bhsd,bhnd->bhsn", q.float(), k.float()) * s
    if bias is not None:
        w += bias
    return torch.nan_to_num(torch.softmax(w, -1)) @ v.float()

def _bias_from_keep_128(keep_128, Sq, Sk, kb):
    b = keep_128.float().repeat_interleave(128, 2).repeat_interleave(kb, 3)[:, :, :Sq, :Sk]
    return torch.where(b.bool(), torch.zeros_like(b), torch.full_like(b, float("-inf")))

def _bias_from_windowed_keep(keep_128, inv_order, Sq, Sk, qb, kb):
    cs, n_q_fg, n_k = 128 // qb, triton.cdiv(Sq, qb), keep_128.shape[-1]
    idx = (inv_order[:, :, :n_q_fg] // cs).unsqueeze(-1).expand(-1, -1, -1, n_k)
    b   = keep_128.gather(2, idx).float().repeat_interleave(qb, 2).repeat_interleave(kb, 3)[:, :, :Sq, :Sk]
    return torch.where(b.bool(), torch.zeros_like(b), torch.full_like(b, float("-inf")))

def _make_fg_keep(B, H, n_q_fg, n_k, density, device):
    keep = (torch.rand(B, H, n_q_fg, n_k, device=device) < density).to(torch.uint8)
    keep[:, :, :, 0] = 1
    return keep


# ── tests ─────────────────────────────────────────────────────────────────────

def run_tests():
    dev, kb, TOL = torch.device("cuda"), 16, 0.05
    cases = [
        # B  H   Sq    Sk    d    qb    dtype
        (1, 1,  128,  128,  64,   16,  torch.bfloat16),
        (1, 1,  128,  128,  64,   32,  torch.bfloat16),
        (1, 1,  128,  128,  64,   64,  torch.bfloat16),
        (1, 1,  128,  128,  64,  128,  torch.bfloat16),
        (1, 4,  256,  256, 128,   16,  torch.bfloat16),
        (1, 4,  256,  256, 128,   32,  torch.bfloat16),
        (2, 2,  256,  256,  64,   16,  torch.bfloat16),
        (1, 2,  128,  256, 128,   64,  torch.bfloat16),
        (1, 4,  384,  384, 128,   32,  torch.bfloat16),
        (1, 4,  192,  256, 128,   16,  torch.bfloat16),
        (1, 4,  500,  400, 128,   32,  torch.bfloat16),
        (1, 4,  256,  300, 128,   64,  torch.bfloat16),
    ]
    ok_all = True
    for strategy in ("consecutive", "windowed"):
        print(f"\n── {strategy} ──")
        for B, H, Sq, Sk, d, qb, dtype in cases:
            q = torch.randn(B, H, Sq, d, device=dev, dtype=dtype)
            k = torch.randn(B, H, Sk, d, device=dev, dtype=dtype)
            v = torch.randn(B, H, Sk, d, device=dev, dtype=dtype)
            nq, nk = triton.cdiv(Sq, qb), triton.cdiv(Sk, kb)
            tag = f"B={B} H={H} Sq={Sq} Sk={Sk} d={d} blk={qb}x{kb}"

            order = inv_order = None
            if strategy == "windowed" and qb < 128:
                order, inv_order = compute_fg_order(
                    torch.ones(B, H, nq, nk, device=dev, dtype=torch.uint8), 128 // qb, Sq
                )

            def run(kf):
                return fa3_fmha_attn_fgblocksparse(
                    q, k, v, kf, q_blocksz=qb, k_blocksz=kb,
                    merge_strategy=strategy, fg_order=order, fg_inv_order=inv_order,
                )

            for label, keep_fg, ref in [
                ("dense",  torch.ones(B, H, nq, nk, device=dev, dtype=torch.uint8),
                           _ref(q, k, v).to(dtype)),
                ("sparse", _make_fg_keep(B, H, nq, nk, 0.5, dev), None),
            ]:
                if label == "sparse":
                    if order is None:
                        bias = _bias_from_keep_128(_keep_merge_to_128(keep_fg, qb, Sq), Sq, Sk, kb)
                    else:
                        bias = _bias_from_windowed_keep(_apply_fg_order(keep_fg, order, 128 // qb), inv_order, Sq, Sk, qb, kb)
                    ref = _ref(q, k, v, bias=bias).to(dtype)
                err = (run(keep_fg).float() - ref.float()).abs().max().item()
                ok  = err < TOL;  ok_all &= ok
                print(f"{'PASS' if ok else 'FAIL'} {label:6} {tag}  err={err:.2e}")

    print(f"\n{'all passed' if ok_all else 'SOME FAILED'}")
    return ok_all


# ── benchmarks ────────────────────────────────────────────────────────────────

def _eff_flops(keep_128, Sq, Sk, d, kb):
    B, H, nq128, _ = keep_128.shape
    q_blk = torch.arange(nq128, device=keep_128.device, dtype=torch.int32)
    q_lens = ((q_blk + 1) * 128).clamp(max=Sq) - q_blk * 128
    k_lens = torch.full((keep_128.shape[-1],), kb, device=keep_128.device, dtype=torch.int32)
    k_lens[-1] = Sk - (keep_128.shape[-1] - 1) * kb
    pairs = ((keep_128.to(torch.int32) * k_lens.view(1,1,1,-1)).sum(-1) * q_lens.view(1,1,nq128)).sum().item()
    return pairs / float(B * H * Sq * Sk)


def run_benchmarks():
    from triton.testing import do_bench
    torch.manual_seed(0)
    dev = torch.device("cuda")
    kb, B, H, Sq, Sk, d = 32, 1, 40, 75600, 75600, 128
    dtype = torch.bfloat16
    q = torch.randn(B, H, Sq, d, device=dev, dtype=dtype)
    k = torch.randn(B, H, Sk, d, device=dev, dtype=dtype)
    v = torch.randn(B, H, Sk, d, device=dev, dtype=dtype)

    dense_ms = do_bench(lambda: _fa3_dense_attn(q, k, v), warmup=20, rep=100)
    dense_tf = 2.0 * B * H * Sq * Sk * d / (dense_ms * 1e-3) / 1e12
    print(f"\nFG-block-sparse FA3 — {torch.cuda.get_device_name(dev)}")
    print(f"B={B} H={H} Sq={Sq} Sk={Sk} D={d} {dtype}  k_blocksz={kb}  (windowed order not timed)\n")
    print(f"{'strategy':>12} {'qb':>4} {'density':>8} {'eff':>8} {'ms':>9} {'TF/s':>9} {'speedup':>9}")
    print(f"{'dense':>12} {'-':>4} {'-':>8} {1.0:8.3f} {dense_ms:9.3f} {dense_tf:9.2f} {1.0:9.2f}")

    for strategy in ("consecutive", "windowed"):
        for qb in (16, 32, 64, 128):
            if qb == 128 and strategy == "windowed":
                continue
            nq, nk, cs = triton.cdiv(Sq, qb), triton.cdiv(Sk, kb), 128 // qb
            for density in (1.0, 0.75, 0.50, 0.25, 0.125):
                kf = (torch.ones(B, H, nq, nk, device=dev, dtype=torch.uint8) if density == 1.0
                      else _make_fg_keep(B, H, nq, nk, density, dev))
                o = io = None
                if strategy == "windowed":
                    o, io = compute_fg_order(kf, cs, Sq)
                k128 = _apply_fg_order(kf, o, cs) if strategy == "windowed" else _keep_merge_to_128(kf, qb, Sq)
                eff = _eff_flops(k128, Sq, Sk, d, kb)
                ms  = do_bench(
                    lambda kf=kf, qb=qb, st=strategy, o=o, io=io: fa3_fmha_attn_fgblocksparse(
                        q, k, v, kf, q_blocksz=qb, k_blocksz=kb, merge_strategy=st, fg_order=o, fg_inv_order=io,
                    ), warmup=20, rep=100)
                tf  = 2.0 * B * H * Sq * Sk * d * eff / (ms * 1e-3) / 1e12
                print(f"{strategy:>12} {qb:>4} {density:>8.3f} {eff:>8.3f} {ms:>9.3f} {tf:>9.2f} {dense_ms/ms:>9.2f}")
            print()


def run_breakdown_benchmarks():
    from triton.testing import do_bench
    from blocksparse_attn_fa3 import _kv_blocks_to_page_table, _prepare_fa3_block_layouts, _fa3_paged_sliced_forward
    from triton_blocksparse import keep_to_kv_indices

    torch.manual_seed(0)
    dev = torch.device("cuda")
    kb, B, H, Sq, Sk, d = 32, 1, 40, 75600, 75600, 128
    density, sm_scale = 0.25, 1.0 / math.sqrt(128)
    nk = triton.cdiv(Sk, kb)
    q = torch.randn(B, H, Sq, d, device=dev, dtype=torch.bfloat16)
    k = torch.randn(B, H, Sk, d, device=dev, dtype=torch.bfloat16)
    v = torch.randn(B, H, Sk, d, device=dev, dtype=torch.bfloat16)

    print(f"\nFG-block-sparse FA3 breakdown — {torch.cuda.get_device_name(dev)}")
    print(f"B={B} H={H} Sq={Sq} Sk={Sk} D={d} k_blocksz={kb} density={density}")
    print(f"{'strategy':>12} {'qb':>4}  {'[offline]':>10}  {'apply':>9} {'gather':>7} {'idx':>7} {'page':>7} {'layouts':>8} {'kernel':>8} {'scatter':>8} {'e2e':>8}")

    for qb in (16, 32, 64):
        nq, cs = triton.cdiv(Sq, qb), 128 // qb
        kf = _make_fg_keep(B, H, nq, nk, density, dev)
        for strategy in ("consecutive", "windowed"):
            o = io = None
            if strategy == "windowed":
                ms_off = do_bench(lambda kf=kf, cs=cs: compute_fg_order(kf, cs, Sq), warmup=3, rep=10)
                o, io  = compute_fg_order(kf, cs, Sq)
                k128   = _apply_fg_order(kf, o, cs)
                ms_app = do_bench(lambda kf=kf, o=o, cs=cs: _apply_fg_order(kf, o, cs), warmup=20, rep=100)
                qr     = _gather_fg_blocks(q, o, qb)
                ms_gat = do_bench(lambda o=o: _gather_fg_blocks(q, o, qb), warmup=20, rep=100)
                outr   = fa3_fmha_attn_blocksparse(qr, k, v, k128, q_blocksz=128, k_blocksz=kb)
                ms_sca = do_bench(lambda io=io: _scatter_fg_blocks(outr, io, qb, Sq), warmup=20, rep=100)
            else:
                ms_off = ms_gat = ms_sca = 0.0
                k128   = _keep_merge_to_128(kf, qb, Sq)
                ms_app = do_bench(lambda kf=kf, qb=qb: _keep_merge_to_128(kf, qb, Sq), warmup=20, rep=100)

            bi  = keep_to_kv_indices(k128.to(torch.uint8))
            pi, pl = _kv_blocks_to_page_table(bi, B=B, H=H, Sk=Sk, k_blocksz=kb, device=dev)
            qf, kp, vp = _prepare_fa3_block_layouts(q, k, v, Sk=Sk, k_blocksz=kb)
            ms_idx = do_bench(lambda k128=k128: keep_to_kv_indices(k128.to(torch.uint8)), warmup=20, rep=100)
            ms_pag = do_bench(lambda: _kv_blocks_to_page_table(bi, B=B, H=H, Sk=Sk, k_blocksz=kb, device=dev), warmup=20, rep=100)
            ms_lay = do_bench(lambda: _prepare_fa3_block_layouts(q, k, v, Sk=Sk, k_blocksz=kb), warmup=20, rep=100)
            ms_ker = do_bench(lambda: _fa3_paged_sliced_forward(qf, kp, vp, pi, pl, sm_scale=sm_scale), warmup=20, rep=100)
            ms_e2e = do_bench(
                lambda kf=kf, qb=qb, st=strategy, o=o, io=io: fa3_fmha_attn_fgblocksparse(
                    q, k, v, kf, q_blocksz=qb, k_blocksz=kb, merge_strategy=st, fg_order=o, fg_inv_order=io,
                ), warmup=20, rep=100)
            print(f"{strategy:>12} {qb:>4}  {ms_off:>10.1f}  {ms_app:>9.3f} {ms_gat:>7.3f} {ms_idx:>7.3f} {ms_pag:>7.3f} {ms_lay:>8.3f} {ms_ker:>8.3f} {ms_sca:>8.3f} {ms_e2e:>8.3f}")
        print()


def run_offline_breakdown():
    """Stage-by-stage timing of compute_fg_order (the offline XOR-ordering step)."""
    from triton.testing import do_bench

    torch.manual_seed(0)
    dev = torch.device("cuda")
    B, H, Sq, Sk = 1, 40, 75600, 75600
    kb = 32
    density = 0.25
    nk = triton.cdiv(Sk, kb)

    print(f"\ncompute_fg_order stage breakdown — {torch.cuda.get_device_name(dev)}")
    print(f"B={B} H={H} Sq={Sq} density={density}")
    print(f"{'qb':>4} {'N_padded':>9} {'sort':>8} {'pack':>8} {'xor_dist':>9} {'topk':>8} {'nn_chain':>9} {'total':>8}")

    for qb in (16, 32, 64):
        cs       = 128 // qb
        N_padded = triton.cdiv(Sq, 128) * cs
        nq       = triton.cdiv(Sq, qb)
        kf       = _make_fg_keep(B, H, nq, nk, density, dev)
        BH       = B * H

        # ── reproduce the internals of compute_fg_order so we can time each step ──

        keep_bool = kf.bool()
        if N_padded > nq:
            keep_bool = torch.cat([keep_bool, keep_bool.new_zeros(B, H, N_padded - nq, nk)], dim=2)
        flat = keep_bool.reshape(BH, N_padded, nk)

        # sort
        ms_sort = do_bench(lambda f=flat: f.sum(-1).argsort(dim=-1), warmup=20, rep=100)
        local_sort  = flat.sum(-1).argsort(dim=-1)
        sorted_flat = flat.gather(1, local_sort.unsqueeze(-1).expand(BH, N_padded, nk))

        # pack
        ms_pack = do_bench(lambda sf=sorted_flat: pack_mask(sf.reshape(BH * N_padded, nk).contiguous()), warmup=20, rep=100)
        packed  = pack_mask(sorted_flat.reshape(BH * N_padded, nk).contiguous())
        W_bits  = packed.shape[1]
        BW      = 128
        W_kern  = math.ceil(N_padded / BW) * BW
        if W_kern != N_padded:
            p      = packed.reshape(BH, N_padded, W_bits)
            packed = torch.cat([p, p.new_zeros(BH, W_kern - N_padded, W_bits)], dim=1).reshape(BH * W_kern, W_bits)

        # xor_dist kernel
        dist = torch.empty(BH * W_kern, W_kern, dtype=torch.int32, device=dev)
        _xor_dist_windowed_kernel[(BH, W_kern // BW, W_kern // BW)](packed, dist, BH * W_kern, W_kern, W_bits, BW)
        ms_xor = do_bench(
            lambda: _xor_dist_windowed_kernel[(BH, W_kern // BW, W_kern // BW)](packed, dist, BH * W_kern, W_kern, W_bits, BW),
            warmup=20, rep=100,
        )

        dist_w = dist.reshape(BH, W_kern, W_kern)
        dist_w.diagonal(dim1=1, dim2=2).fill_(nk + 1)
        if W_kern > N_padded:
            dist_w[:, N_padded:, :] = dist_w[:, :, N_padded:] = nk + 1

        # topk
        k_cur = min(32, N_padded - 1)
        ms_topk = do_bench(
            lambda: torch.topk(dist_w[:, :N_padded, :].reshape(BH * N_padded, W_kern), k=k_cur, largest=False),
            warmup=20, rep=100,
        )
        _, bl  = torch.topk(dist_w[:, :N_padded, :].reshape(BH * N_padded, W_kern), k=k_cur, largest=False)
        bl_bh  = bl.clamp(max=N_padded - 1).to(torch.int32).reshape(BH, N_padded, k_cur)

        # nn_chain (CPU, per-head loop — time the full loop)
        bl_cpu = bl_bh.cpu()
        ms_nn  = do_bench(
            lambda: [_nn_chain_ext.nn_chain_cpu(bl_cpu[i]) for i in range(BH)],
            warmup=3, rep=10,
        )

        ms_total = do_bench(lambda kf=kf, cs=cs: compute_fg_order(kf, cs, Sq), warmup=3, rep=10)

        print(f"{qb:>4} {N_padded:>9} {ms_sort:>8.3f} {ms_pack:>8.3f} {ms_xor:>9.3f} {ms_topk:>8.3f} {ms_nn:>9.3f} {ms_total:>8.3f}")


if __name__ == "__main__":
    if "--offline" in sys.argv:
        run_offline_breakdown()
    elif "--breakdown" in sys.argv:
        run_breakdown_benchmarks()
    elif "--bench" in sys.argv:
        run_benchmarks()
    else:
        sys.exit(0 if run_tests() else 1)
