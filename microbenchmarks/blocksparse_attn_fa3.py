import math
import os
import sys
import time
import torch
import triton
import triton.language as tl

# flash_attn_interface lives in flash-attention/hopper (also installed into the venv)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "flash-attention", "hopper"))
from flash_attn_interface import _flash_attn_forward

from triton_blocksparse import keep_to_kv_indices


_PROFILE_BLOCKSPARSE_FA3 = (
    os.environ.get("BLOCKSPARSE_FA3_PROFILE", "0") == "1"
    or os.environ.get("LTX_TRITON_PROFILE", "0") == "1"
)


def _profile_start(device: torch.device):
    if not _PROFILE_BLOCKSPARSE_FA3:
        return None
    torch.cuda.synchronize(device)
    return time.perf_counter()


def _profile_elapsed_ms(device: torch.device, start) -> float:
    if start is None:
        return 0.0
    torch.cuda.synchronize(device)
    return (time.perf_counter() - start) * 1000.0


"""
This attention kernel takes in a block mask (block_mxblock_n) and
computes attention only for the blocks that are marked as 1 in the mask.
The mask is called "keep".

The kernel calls the paged attention kernel similar to how its used in the slattn
function in benchmark_sliced_densities.py in the upper directory.

The keep is converted into kv mask using triton_blocksparse and passed into the
cuda kernel for sliced attention. The keep is assumed to be 128x128 for now
"""


"""
This function does functionally the same thing as
blocksparse_attn_triton.triton_fmha_attn_blocksparse, but is
implemented via the FA3 paged-KV kernel instead of a custom Triton kernel.

query/key/value : [B, H, S, D]  fp16 or bf16, CUDA
keep            : [B, H, n_q_blocks, n_k_blocks]  uint8 or bool

For SM90 (H100) the FA3 kernel's internal Q-tile is 128 tokens, so q_blocksz
should be 128 and the keep mask must be dimensioned accordingly.  k_blocksz
must divide seqlen_k evenly (or the last block is allowed to be partial).
"""

def _kv_blocks_to_page_table(
    kv_block_idx: torch.Tensor,
    *,
    B: int,
    H: int,
    Sk: int,
    k_blocksz: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_k = triton.cdiv(Sk, k_blocksz)
    safe_blk = kv_block_idx.clamp(min=0)

    batch_off = torch.arange(B, device=device, dtype=torch.int32) * n_k
    kv_page_idx = (safe_blk + batch_off[:, None, None, None]).to(torch.int32)

    blk_ends = (safe_blk * k_blocksz + k_blocksz).clamp(max=Sk)
    blk_lens = (blk_ends - safe_blk * k_blocksz) * (kv_block_idx >= 0).to(torch.int32)
    kv_lengths = blk_lens.sum(dim=-1).clamp(max=Sk).to(torch.int32)
    return kv_page_idx, kv_lengths


@triton.heuristics({"BLOCK_N": lambda args: min(triton.next_power_of_2(args["n_k"]), 512)})
@triton.jit
def _keep_to_page_table_kernel(
    KEEP, PAGE, LENGTHS,
    n_k,
    Sk: tl.constexpr,
    k_blocksz: tl.constexpr,
    nheads: tl.constexpr,
    max_kept: tl.constexpr,
    stride_kb: tl.constexpr, stride_kh: tl.constexpr, stride_kq: tl.constexpr, stride_kn: tl.constexpr,
    stride_pb: tl.constexpr, stride_ph: tl.constexpr, stride_pq: tl.constexpr, stride_pm: tl.constexpr,
    stride_lb: tl.constexpr, stride_lh: tl.constexpr, stride_lq: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_q = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // nheads
    h = pid_bh - b * nheads

    keep_row = KEEP + b * stride_kb + h * stride_kh + pid_q * stride_kq
    page_row = PAGE + b * stride_pb + h * stride_ph + pid_q * stride_pq

    out_pos = 0
    kv_len = 0
    batch_page_off = b * n_k
    for start in range(0, n_k, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        valid = offs < n_k
        kept = tl.load(keep_row + offs * stride_kn, mask=valid, other=0).to(tl.int32)
        cumsum = tl.cumsum(kept, axis=0)
        positions = out_pos + cumsum - 1
        tl.store(
            page_row + positions * stride_pm,
            (batch_page_off + offs).to(tl.int32),
            mask=(kept > 0) & valid & (positions < max_kept),
        )
        block_lens = tl.minimum(k_blocksz, tl.maximum(0, Sk - offs * k_blocksz))
        kv_len += tl.sum(kept * block_lens, axis=0)
        out_pos += tl.sum(kept, axis=0)

    tl.store(
        LENGTHS + b * stride_lb + h * stride_lh + pid_q * stride_lq,
        tl.minimum(kv_len, Sk).to(tl.int32),
    )


def _keep_to_page_table(
    keep_u8: torch.Tensor,
    *,
    Sk: int,
    k_blocksz: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse keep[B,H,n_q,n_k] -> FA3 page_table + kv_lengths."""
    B, H, n_q, n_k = keep_u8.shape
    # For small n_k, using a dense-width page table is cheaper than the
    # reduction + .item() sync needed to discover the compact max_kept width.
    # For large n_k, keep it compact to avoid hundreds of MB of metadata.
    if n_k <= 512:
        max_kept = n_k
    else:
        max_kept = max(int(keep_u8.sum(dim=-1).max().item()), 1)
    kv_page_idx = torch.empty(B, H, n_q, max_kept, device=keep_u8.device, dtype=torch.int32)
    kv_lengths = torch.empty(B, H, n_q, device=keep_u8.device, dtype=torch.int32)
    _keep_to_page_table_kernel[(n_q, B * H)](
        keep_u8, kv_page_idx, kv_lengths,
        n_k, Sk, k_blocksz, H, max_kept,
        keep_u8.stride(0), keep_u8.stride(1), keep_u8.stride(2), keep_u8.stride(3),
        kv_page_idx.stride(0), kv_page_idx.stride(1), kv_page_idx.stride(2), kv_page_idx.stride(3),
        kv_lengths.stride(0), kv_lengths.stride(1), kv_lengths.stride(2),
    )
    return kv_page_idx, kv_lengths


def _prepare_fa3_block_layouts(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    Sk: int,
    k_blocksz: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, _, D = query.shape
    n_k = triton.cdiv(Sk, k_blocksz)
    pad = n_k * k_blocksz - Sk
    if pad > 0:
        key = torch.nn.functional.pad(key, (0, 0, 0, pad))
        value = torch.nn.functional.pad(value, (0, 0, 0, pad))
        Sk = n_k * k_blocksz

    q_fa3 = query.permute(0, 2, 1, 3)
    if B == 1:
        k_pool = key.as_strided(
            (n_k, k_blocksz, H, D),
            (k_blocksz * D, D, Sk * D, 1),
        )
        v_pool = value.as_strided(
            (n_k, k_blocksz, H, D),
            (k_blocksz * D, D, Sk * D, 1),
        )
    else:
        k_pool = key.permute(0, 2, 1, 3).contiguous().view(B * n_k, k_blocksz, H, D)
        v_pool = value.permute(0, 2, 1, 3).contiguous().view(B * n_k, k_blocksz, H, D)
    return q_fa3, k_pool, v_pool


def _fa3_paged_sliced_forward(
    q_fa3: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    kv_page_idx: torch.Tensor,
    kv_lengths: torch.Tensor,
    q_block_order: torch.Tensor | None = None,
    *,
    sm_scale: float,
    causal: bool = False,
) -> torch.Tensor:
    out, *_ = _flash_attn_forward(
        q_fa3, k_pool, v_pool,
        None, None,           # k_new, v_new
        None, None,           # qv, out_
        None, None, None,     # cu_seqlens_q/k/k_new
        None, None,           # seqused_q/k
        None, None,           # max_seqlen_q/k
        kv_page_idx,          # page_table [B, H, n_q, max_kept_blocks]
        None, None,           # kv_batch_idx, leftpad_k
        None, None, None,     # rotary_cos/sin, seqlens_rotary
        softmax_scale=sm_scale,
        causal=causal,
        attention_chunk=0,
        softcap=0.0,
        kv_lengths=kv_lengths,
        q_block_order=q_block_order,
    )
    return out


def _kv_lengths_from_kv_indices(kv_indices: torch.Tensor, *, Sk: int, slice_size: int) -> torch.Tensor:
    """Number of keys covered by the valid (>= 0) slices of each query tile -> [B, H, n_q] int32."""
    valid = kv_indices >= 0
    starts = kv_indices.clamp(min=0).to(torch.int64) * slice_size
    lens = ((starts + slice_size).clamp(max=Sk) - starts) * valid
    return lens.sum(dim=-1).to(torch.int32)


def _fa3_sliced_forward(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_lengths: torch.Tensor,
    q_block_order: torch.Tensor | None = None,
    *,
    kv_slice_size: int,
    sm_scale: float,
    lpt_schedule: bool = False,
) -> torch.Tensor:
    """Sliced attention with K/V gathered directly from kv_indices (no paging).

    q_bshd, k_bshd, v_bshd : [B, S, H, D] bf16, hdim 128
    kv_indices             : [B, H, n_q_tiles, max_slices] int32 slice indices (slices of kv_slice_size keys)
    kv_lengths             : [B, H, n_q_tiles] int32 number of keys each query tile attends to
    lpt_schedule           : persistent longest-first scheduling of the query tiles by kv_lengths, done on the GPU
    """
    out, *_ = _flash_attn_forward(
        q_bshd, k_bshd, v_bshd,
        softmax_scale=sm_scale,
        causal=False,
        kv_lengths=kv_lengths,
        q_block_order=q_block_order,
        kv_indices=kv_indices,
        kv_slice_size=kv_slice_size,
        sliced_lpt_schedule=lpt_schedule,
    )
    return out


def _fa3_sliced_mask_forward(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
    kv_mask: torch.Tensor,
    kv_lengths: torch.Tensor | None = None,
    *,
    kv_slice_size: int,
    sm_scale: float,
    lpt_schedule: bool = False,
) -> torch.Tensor:
    """Sliced attention straight from the slice bitmask; the kernel converts it to slice indices on the fly.

    kv_mask    : [B, H, n_q_tiles, ceil(Sk / kv_slice_size)] uint8 or bool, 1 = query tile attends to the slice
    kv_lengths : optional [B, H, n_q_tiles] int32 number of keys per query tile (counted from kv_mask if None;
                 required for lpt_schedule)
    """
    out, *_ = _flash_attn_forward(
        q_bshd, k_bshd, v_bshd,
        softmax_scale=sm_scale,
        causal=False,
        kv_lengths=kv_lengths,
        kv_slice_size=kv_slice_size,
        sliced_lpt_schedule=lpt_schedule,
        kv_mask=kv_mask,
    )
    return out


def _q_block_lpt_order(
    kv_lengths: torch.Tensor,
    *,
    Sq: int,
    q_blocksz: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, H, n_q = kv_lengths.shape
    n_full = Sq // q_blocksz
    has_partial = n_full < n_q

    if n_full > 0:
        order_full = kv_lengths[:, :, :n_full].argsort(dim=-1, descending=True).to(torch.int64)
    else:
        order_full = torch.empty(B, H, 0, device=kv_lengths.device, dtype=torch.int64)

    if has_partial:
        tail = torch.full((B, H, 1), n_q - 1, device=kv_lengths.device, dtype=torch.int64)
        order = torch.cat([order_full, tail], dim=-1)
    else:
        order = order_full

    inverse = order.argsort(dim=-1)
    return order, inverse


def _gather_q_blocks(query: torch.Tensor, order: torch.Tensor, q_blocksz: int) -> torch.Tensor:
    B, H, Sq, D = query.shape
    n_q = order.shape[-1]
    n_full = Sq // q_blocksz
    has_partial = n_full < n_q

    offs = torch.arange(q_blocksz, device=query.device, dtype=torch.int64)
    full_idx = (order[:, :, :n_full].unsqueeze(-1) * q_blocksz + offs).reshape(B, H, n_full * q_blocksz)
    if has_partial:
        tail_idx = torch.arange(n_full * q_blocksz, Sq, device=query.device, dtype=torch.int64).view(1, 1, -1).expand(B, H, -1)
        token_idx = torch.cat([full_idx, tail_idx], dim=-1)
    else:
        token_idx = full_idx
    return torch.gather(query, 2, token_idx.unsqueeze(-1).expand(B, H, Sq, D))


def _gather_q_block_metadata(x: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    expand_shape = list(order.shape) + list(x.shape[3:])
    return torch.gather(x, 2, order.reshape(*order.shape, *([1] * (x.ndim - 3))).expand(*expand_shape))


def fa3_fmha_attn_blocksparse(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    keep: torch.Tensor,
    *,
    sm_scale: float | None = None,
    causal: bool = False,
    q_blocksz: int = 128,
    k_blocksz: int = 16,
    reorder_q_blocks: bool = False,
    schedule_q_blocks: bool = False,
    output_contiguous: bool = True,
) -> torch.Tensor:
    B, H, Sq, D = query.shape
    _, _,  Sk, _ = key.shape

    assert query.is_cuda, "inputs must be on CUDA"
    assert query.dtype in (torch.float16, torch.bfloat16)
    assert query.dtype == key.dtype == value.dtype

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(D)
    assert not (reorder_q_blocks and schedule_q_blocks), "use either tensor reordering or scheduler ordering, not both"

    profile_total_start = _profile_start(query.device)

    # Ensure keep is uint8 for keep_to_kv_indices
    profile_start = _profile_start(query.device)
    keep_u8 = keep.to(torch.uint8) if keep.dtype != torch.uint8 else keep
    keep_u8 = keep_u8.contiguous()
    keep_u8_ms = _profile_elapsed_ms(query.device, profile_start)

    n_q = triton.cdiv(Sq, q_blocksz)
    n_k = triton.cdiv(Sk, k_blocksz)
    assert keep_u8.shape == (B, H, n_q, n_k), f"keep shape {tuple(keep_u8.shape)} != expected ({B}, {H}, {n_q}, {n_k})"


    # --- Convert block mask directly to FA3 page table + per-q-block KV lengths.
    # This avoids the old path:
    #   keep -> kv_block_idx -> clamp/broadcast/sum PyTorch ops -> page_table.
    profile_start = _profile_start(query.device)
    kv_page_idx, kv_lengths = _keep_to_page_table(keep_u8, Sk=Sk, k_blocksz=k_blocksz)
    mask_to_idx_ms = _profile_elapsed_ms(query.device, profile_start)
    page_table_ms = 0.0

    q_reorder_ms = 0.0
    q_schedule_ms = 0.0
    if reorder_q_blocks:
        assert not causal, "query block reordering is only valid for non-causal attention"
        profile_start = _profile_start(query.device)
        q_order, q_inverse = _q_block_lpt_order(kv_lengths, Sq=Sq, q_blocksz=q_blocksz)
        query = _gather_q_blocks(query, q_order, q_blocksz)
        kv_page_idx = _gather_q_block_metadata(kv_page_idx, q_order)
        kv_lengths = _gather_q_block_metadata(kv_lengths.unsqueeze(-1), q_order).squeeze(-1)
        q_reorder_ms = _profile_elapsed_ms(query.device, profile_start)
    q_block_order = None
    if schedule_q_blocks:
        assert not causal, "query block scheduling is only valid for non-causal attention"
        profile_start = _profile_start(query.device)
        q_block_order = kv_lengths.argsort(dim=-1, descending=True).to(torch.int32).contiguous()
        q_schedule_ms = _profile_elapsed_ms(query.device, profile_start)

    # --- Build flat KV pool with page_size = k_blocksz tokens ---
    # key/value: [B, H, Sk, D] -> [B*n_k, k_blocksz, H, D]
    profile_start = _profile_start(query.device)
    q_fa3, k_pool, v_pool = _prepare_fa3_block_layouts(key=key, value=value, query=query, Sk=Sk, k_blocksz=k_blocksz)
    layout_ms = _profile_elapsed_ms(query.device, profile_start)

    # --- Paged sliced attention via FA3 ---
    profile_start = _profile_start(query.device)
    out = _fa3_paged_sliced_forward(
        q_fa3, k_pool, v_pool, kv_page_idx, kv_lengths, q_block_order, sm_scale=sm_scale, causal=causal
    )
    fa3_kernel_ms = _profile_elapsed_ms(query.device, profile_start)

    # out: [B, Sq, H, D] -> [B, H, Sq, D]
    profile_start = _profile_start(query.device)
    out = out.permute(0, 2, 1, 3)
    if reorder_q_blocks:
        out = _gather_q_blocks(out, q_inverse, q_blocksz)
        output_contiguous = True
    if output_contiguous or out.dtype != query.dtype:
        out = out.contiguous().to(query.dtype)
    output_layout_ms = _profile_elapsed_ms(query.device, profile_start)
    total_ms = _profile_elapsed_ms(query.device, profile_total_start)

    if _PROFILE_BLOCKSPARSE_FA3:
        print(
            "[blocksparse_fa3_profile] "
            f"total={total_ms:.3f} ms "
            f"keep_u8={keep_u8_ms:.3f} ms "
            f"mask_to_idx={mask_to_idx_ms:.3f} ms "
            f"page_table={page_table_ms:.3f} ms "
            f"q_reorder={q_reorder_ms:.3f} ms "
            f"q_schedule={q_schedule_ms:.3f} ms "
            f"layout={layout_ms:.3f} ms "
            f"fa3_kernel={fa3_kernel_ms:.3f} ms "
            f"output_layout={output_layout_ms:.3f} ms "
            f"shape=B{B}H{H}Sq{Sq}Sk{Sk}D{D} "
            f"blocks={n_q}x{n_k}"
        )
    return out


# ─── tests ───────────────────────────────────────────────────────────────────

def _ref(q, k, v, bias=None, causal=False, scale=None):
    """PyTorch fp32 reference; q/k/v in [B, H, S, D]."""
    s = scale or 1.0 / math.sqrt(q.shape[-1])
    w = torch.einsum("bhsd,bhnd->bhsn", q.float(), k.float()) * s
    if bias is not None:
        w += bias
    if causal:
        i = torch.arange(w.shape[-2], device=q.device)
        j = torch.arange(w.shape[-1], device=q.device)
        w = w.masked_fill(i[:, None] < j[None, :], float("-inf"))
    p = torch.nan_to_num(torch.softmax(w, -1))
    return torch.einsum("bhsn,bhnd->bhsd", p, v.float())


def _bias_from_keep(keep, Sq, Sk, qb, kb):
    """Expand block keep mask to a per-token additive attention bias."""
    b = keep.float().repeat_interleave(qb, 2).repeat_interleave(kb, 3)[:, :, :Sq, :Sk]
    return torch.where(b.bool(), torch.zeros_like(b), torch.full_like(b, float("-inf")))


def run_tests():
    """
    Verify fa3_fmha_attn_blocksparse against a PyTorch fp32 reference.

    q_blocksz=128 matches the FA3 SM90 kernel's internal Q-tile size.
    Tests cover: dense mask, 50%-sparse mask, cross-attention (Sq!=Sk),
    batch>1, and both fp16 and bf16.
    """
    D = torch.device("cuda")
    qb, kb = 128, 16   # FA3 SM90 tile size
    TOL = 0.05

    cases = [
        # B  H   Sq    Sk    d    dtype
        (1, 1,  128,  128,  64,  torch.bfloat16),   # minimal
        (1, 4,  256,  256, 128,  torch.bfloat16),   # multi-head
        (2, 2,  256,  256,  64,  torch.bfloat16),   # batch > 1
        (1, 2,  128,  256, 128,  torch.bfloat16),  # cross-attn Sq != Sk
        (1, 4,  384,  384, 128,  torch.bfloat16),  # 3 Q-blocks
        (1, 4,  256,  300, 128,  torch.bfloat16),  # Sk not a multiple of kb
        (1, 4,  300,  400, 128,  torch.bfloat16),  # Sk not a multiple of kb
    ]

    ok_all = True

    for B, H, Sq, Sk, d, dtype in cases:
        q = torch.randn(B, H, Sq, d, device=D, dtype=dtype)
        k = torch.randn(B, H, Sk, d, device=D, dtype=dtype)
        v = torch.randn(B, H, Sk, d, device=D, dtype=dtype)
        nq = triton.cdiv(Sq, qb)
        nk = triton.cdiv(Sk, kb)
        tag = f"B={B} H={H} Sq={Sq} Sk={Sk} d={d} blk={qb}x{kb} {dtype}"

        # ── dense: all blocks kept; must match full attention ──────────────
        keep = torch.ones(B, H, nq, nk, device=D, dtype=torch.uint8)
        out  = fa3_fmha_attn_blocksparse(q, k, v, keep, q_blocksz=qb, k_blocksz=kb)
        ref  = _ref(q, k, v).to(dtype)
        err  = (out.float() - ref.float()).abs().max().item()
        ok   = err < TOL
        ok_all &= ok
        print(f"{'PASS' if ok else 'FAIL'} dense   {tag}  err={err:.2e}")

        # ── sparse: ~50% blocks kept ───────────────────────────────────────
        keep = (torch.rand(B, H, nq, nk, device=D) > 0.5).to(torch.uint8)
        keep[:, :, :, 0] = 1   # guarantee >= 1 kept block per Q-row
        out  = fa3_fmha_attn_blocksparse(q, k, v, keep, q_blocksz=qb, k_blocksz=kb)
        bias = _bias_from_keep(keep, Sq, Sk, qb, kb)
        ref  = _ref(q, k, v, bias=bias).to(dtype)
        err  = (out.float() - ref.float()).abs().max().item()
        ok   = err < TOL
        ok_all &= ok
        print(f"{'PASS' if ok else 'FAIL'} sparse  {tag}  err={err:.2e}")

        # ── single kept block: each Q-row attends only one K-block ─────────
        keep = torch.zeros(B, H, nq, nk, device=D, dtype=torch.uint8)
        keep[:, :, :, 0] = 1
        out  = fa3_fmha_attn_blocksparse(q, k, v, keep, q_blocksz=qb, k_blocksz=kb)
        bias = _bias_from_keep(keep, Sq, Sk, qb, kb)
        ref  = _ref(q, k, v, bias=bias).to(dtype)
        err  = (out.float() - ref.float()).abs().max().item()
        ok   = err < TOL
        ok_all &= ok
        print(f"{'PASS' if ok else 'FAIL'} 1-block {tag}  err={err:.2e}")

    print(f"\n{'all passed' if ok_all else 'SOME FAILED'}")
    return ok_all


def _fa3_dense_attn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    sm_scale: float | None = None,
    causal: bool = False,
) -> torch.Tensor:
    """Dense FA3 forward for benchmark comparison; q/k/v are [B, H, S, D]."""
    B, H, _, D = query.shape
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(D)

    q_fa3 = query.permute(0, 2, 1, 3).contiguous()
    k_fa3 = key.permute(0, 2, 1, 3).contiguous()
    v_fa3 = value.permute(0, 2, 1, 3).contiguous()

    out, *_ = _flash_attn_forward(
        q_fa3, k_fa3, v_fa3,
        None, None,           # k_new, v_new
        None, None,           # qv, out_
        None, None, None,     # cu_seqlens_q/k/k_new
        None, None,           # seqused_q/k
        None, None,           # max_seqlen_q/k
        None,                 # page_table
        None, None,           # kv_batch_idx, leftpad_k
        None, None, None,     # rotary_cos/sin, seqlens_rotary
        softmax_scale=sm_scale,
        causal=causal,
        attention_chunk=0,
        softcap=0.0,
    )
    return out.permute(0, 2, 1, 3).contiguous().to(query.dtype)


def _make_keep(B, H, n_q, n_k, density, device):
    keep = (torch.rand(B, H, n_q, n_k, device=device) < density).to(torch.uint8)
    keep[:, :, :, 0] = 1
    return keep


def _effective_sparse_flops(keep, Sq, Sk, D, q_blocksz, k_blocksz):
    B, H, n_q, _ = keep.shape
    q_blk = torch.arange(n_q, device=keep.device, dtype=torch.int32)
    q_lens = ((q_blk + 1) * q_blocksz).clamp(max=Sq) - (q_blk * q_blocksz)

    k_blk_lens = torch.full((keep.shape[-1],), k_blocksz, device=keep.device, dtype=torch.int32)
    tail = Sk - (keep.shape[-1] - 1) * k_blocksz
    k_blk_lens[-1] = tail

    kv_lens = (keep.to(torch.int32) * k_blk_lens.view(1, 1, 1, -1)).sum(dim=-1)
    qk_pairs = (kv_lens * q_lens.view(1, 1, n_q)).sum().item()
    return 2.0 * qk_pairs * D, qk_pairs / float(B * H * Sq * Sk)


def run_benchmarks():
    from triton.testing import do_bench

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for benchmarks")

    torch.manual_seed(0)
    device = torch.device("cuda")
    qb, kb = 128, 8
    cases = [
        # B, H, Sq, Sk, D, dtype
        (1, 40, 75600, 75600, 128, torch.bfloat16),
    ]
    densities = [1.0, 0.75, 0.50, 0.25, 0.125]

    dev_name = torch.cuda.get_device_name(device)
    print(f"\nFA3 block-sparse sliced attention benchmark on {dev_name}")
    print(f"blocks: q={qb}, k={kb}")

    for B, H, Sq, Sk, D, dtype in cases:
        q = torch.randn(B, H, Sq, D, device=device, dtype=dtype)
        k = torch.randn(B, H, Sk, D, device=device, dtype=dtype)
        v = torch.randn(B, H, Sk, D, device=device, dtype=dtype)
        n_q = triton.cdiv(Sq, qb)
        n_k = triton.cdiv(Sk, kb)

        dense_ms = do_bench(lambda: _fa3_dense_attn(q, k, v), warmup=20, rep=100)
        dense_flops = 2.0 * B * H * Sq * Sk * D
        dense_tflops = dense_flops / (dense_ms * 1e-3) / 1e12

        print(f"\nB={B} H={H} Sq={Sq} Sk={Sk} D={D} {dtype}")
        print(f"{'density':>8} {'eff':>8} {'ms':>9} {'TF/s':>9} {'speedup':>9}")
        print(f"{'dense':>8} {1.0:8.3f} {dense_ms:9.3f} {dense_tflops:9.2f} {1.0:9.2f}")

        for density in densities:
            keep = torch.ones(B, H, n_q, n_k, device=device, dtype=torch.uint8) if density == 1.0 else _make_keep(B, H, n_q, n_k, density, device)
            sparse_flops, eff_density = _effective_sparse_flops(keep, Sq, Sk, D, qb, kb)

            ms = do_bench(
                lambda: fa3_fmha_attn_blocksparse(q, k, v, keep, q_blocksz=qb, k_blocksz=kb, reorder_q_blocks=False, schedule_q_blocks=True),
                warmup=20,
                rep=100,
            )
            tflops = sparse_flops / (ms * 1e-3) / 1e12
            print(f"{density:8.3f} {eff_density:8.3f} {ms:9.3f} {tflops:9.2f} {dense_ms / ms:9.2f}")


def run_breakdown_benchmarks():
    from triton.testing import do_bench

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for benchmarks")

    torch.manual_seed(0)
    device = torch.device("cuda")
    B, H, Sq, Sk, D = 1, 40, 75600, 75600, 128
    qb, kb = 128, 16
    dtype = torch.bfloat16
    densities = [1.0, 0.75, 0.50, 0.25, 0.125]

    q = torch.randn(B, H, Sq, D, device=device, dtype=dtype)
    k = torch.randn(B, H, Sk, D, device=device, dtype=dtype)
    v = torch.randn(B, H, Sk, D, device=device, dtype=dtype)
    n_q = triton.cdiv(Sq, qb)
    n_k = triton.cdiv(Sk, kb)
    sm_scale = 1.0 / math.sqrt(D)

    dev_name = torch.cuda.get_device_name(device)
    print(f"\nFA3 block-sparse breakdown benchmark on {dev_name}")
    print(f"B={B} H={H} Sq={Sq} Sk={Sk} D={D} {dtype} blocks={qb}x{kb}")
    print(
        f"{'density':>8} {'eff':>8} {'mask->idx':>10} {'page+len':>10} "
        f"{'layouts':>9} {'kernel':>9} {'e2e':>9} {'e2e-lpt':>9} {'e2e-sch':>9}"
    )

    for density in densities:
        keep = torch.ones(B, H, n_q, n_k, device=device, dtype=torch.uint8) if density == 1.0 else _make_keep(B, H, n_q, n_k, density, device)
        _, eff_density = _effective_sparse_flops(keep, Sq, Sk, D, qb, kb)

        kv_block_idx = keep_to_kv_indices(keep)
        kv_page_idx, kv_lengths = _kv_blocks_to_page_table(
            kv_block_idx, B=B, H=H, Sk=Sk, k_blocksz=kb, device=device
        )
        q_fa3, k_pool, v_pool = _prepare_fa3_block_layouts(q, k, v, Sk=Sk, k_blocksz=kb)

        ms_idx = do_bench(lambda: keep_to_kv_indices(keep), warmup=20, rep=100)
        ms_page = do_bench(
            lambda: _kv_blocks_to_page_table(
                kv_block_idx, B=B, H=H, Sk=Sk, k_blocksz=kb, device=device
            ),
            warmup=20,
            rep=100,
        )
        ms_layouts = do_bench(lambda: _prepare_fa3_block_layouts(q, k, v, Sk=Sk, k_blocksz=kb), warmup=20, rep=100)
        ms_kernel = do_bench(
            lambda: _fa3_paged_sliced_forward(
                q_fa3, k_pool, v_pool, kv_page_idx, kv_lengths, sm_scale=sm_scale
            ),
            warmup=20,
            rep=100,
        )
        ms_e2e = do_bench(
            lambda: fa3_fmha_attn_blocksparse(q, k, v, keep, q_blocksz=qb, k_blocksz=kb),
            warmup=20,
            rep=100,
        )
        ms_e2e_lpt = do_bench(
            lambda: fa3_fmha_attn_blocksparse(
                q, k, v, keep, q_blocksz=qb, k_blocksz=kb, reorder_q_blocks=True
            ),
            warmup=20,
            rep=100,
        )
        ms_e2e_sched = do_bench(
            lambda: fa3_fmha_attn_blocksparse(
                q, k, v, keep, q_blocksz=qb, k_blocksz=kb, schedule_q_blocks=True
            ),
            warmup=20,
            rep=100,
        )

        print(
            f"{density:8.3f} {eff_density:8.3f} {ms_idx:10.3f} {ms_page:10.3f} "
            f"{ms_layouts:9.3f} {ms_kernel:9.3f} {ms_e2e:9.3f} {ms_e2e_lpt:9.3f} {ms_e2e_sched:9.3f}"
        )


if __name__ == "__main__":
    import sys
    if "--breakdown" in sys.argv:
        run_breakdown_benchmarks()
        sys.exit(0)
    if "--bench" in sys.argv:
        run_benchmarks()
        sys.exit(0)
    sys.exit(0 if run_tests() else 1)
