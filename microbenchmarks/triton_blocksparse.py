from __future__ import annotations

import math
from typing import Optional

import torch
import triton
import triton.language as tl


def _block_mean(x: torch.Tensor, S: int, block: int, n_blocks: int) -> torch.Tensor:
    """[B, S, H, D] -> [B, H, n_blocks, D], mean-pooled per block (fp32)."""
    B, _, H, D = x.shape
    pad = n_blocks * block - S
    if pad > 0:
        x = torch.cat([x, x.new_zeros(B, pad, H, D)], dim=1)
    sums   = x.view(B, n_blocks, block, H, D).sum(dim=2, dtype=torch.float32)
    counts = x.new_full((n_blocks,), float(block), dtype=torch.float32)
    if pad > 0:
        counts[-1] = float(block - pad)
    return (sums / counts.view(1, n_blocks, 1, 1)).permute(0, 2, 1, 3).contiguous()


# ─────────────────────────────────────────────────────────────────────────────
# Fused softmax + top-p  (Triton kernel)
#
# Per row (b, h, q_block): load logits → softmax in fp32 → 18-step binary
# search for the top-p threshold → write bool keep mask.
#
# Why binary search instead of sort:
#   sort [B,H,n_q,n_k] allocates sorted_p (889 MB fp32) + sorted_idx (1.78 GB
#   int64) and runs ~11 radix passes over each — ~15 ms at S=75600, blk=32.
#   Binary search reads logits once and writes keep once (no intermediates).
#
# Invariant: coverage(lo) >= topp_p, coverage(hi) < topp_p throughout.
# After 18 steps: |hi - lo| < p_max / 2^18 ≈ 4e-6 relative precision.
# ─────────────────────────────────────────────────────────────────────────────

def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


@triton.jit
def _softmax_topp_kernel(
    logits_ptr, mask_ptr,
    n_k,
    stride_lr, stride_lc,
    stride_mr, stride_mc,
    topp_p,
    NK: tl.constexpr,   # next power-of-2 >= n_k; controls register allocation
):
    """One program per (b*H*n_q) row.  Grid = (B*H*n_q,)."""
    row   = tl.program_id(0)
    k_off = tl.arange(0, NK)
    real  = k_off < n_k

    # ── load logits; pad out-of-bounds slots with -inf so exp → 0 ──────────
    logit = tl.load(
        logits_ptr + row * stride_lr + k_off * stride_lc,
        mask=real, other=float("-inf"),
    ).to(tl.float32)

    # ── stable softmax ───────────────────────────────────────────────────────
    x_max = tl.max(logit, axis=0)
    e     = tl.exp(logit - x_max)
    e     = tl.where(real, e, 0.0)
    p     = e / tl.sum(e, axis=0)          # padded slots → 0.0

    # ── binary search for largest threshold t s.t. sum(p[p >= t]) >= topp_p ─
    p_max = tl.max(p, axis=0)
    lo    = p_max * 0.0                     # 0.0  → coverage = 1.0 >= topp_p
    hi    = p_max + 1.0                     # >1.0 → coverage = 0.0 <  topp_p
    for _ in tl.static_range(18):
        mid     = (lo + hi) * 0.5
        covered = tl.sum(tl.where(p >= mid, p, 0.0))
        lo      = tl.where(covered >= topp_p, mid, lo)
        hi      = tl.where(covered >= topp_p, hi,  mid)

    # ── store bool mask ──────────────────────────────────────────────────────
    tl.store(
        mask_ptr + row * stride_mr + k_off * stride_mc,
        (p >= lo) & real,
        mask=real,
    )


def _fused_softmax_topp(logits: torch.Tensor, topp_p: float) -> torch.Tensor:
    """logits [B, H, n_q, n_k] (any float dtype) → bool keep mask, same shape."""
    *leading, n_q, n_k = logits.shape
    flat = logits.contiguous().view(-1, n_k)
    out  = torch.empty_like(flat, dtype=torch.bool)
    NK   = _next_pow2(max(n_k, 2))
    _softmax_topp_kernel[(flat.shape[0],)](
        flat, out,
        n_k,
        flat.stride(0), flat.stride(1),
        out.stride(0),  out.stride(1),
        topp_p,
        NK=NK,
        num_warps=max(1, NK // 256),
    )
    return out.view(*leading, n_q, n_k)


def compute_meanqktopp_keep_mask(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    topp_p: float = 0.90,
    softmax_scale: Optional[float] = None,
    block_m: int = 128,
    block_n: int = 128,
) -> torch.Tensor:
    """Return keep[B, H, n_q_blocks, n_k_blocks] bool mask via block-mean top-p.

    1. Mean-pool Q and K into per-block representatives (fp32, no .float() copy).
    2. Block-level QK^T in fp32.
    3. Fused softmax + binary-search top-p in Triton (no sort, no index tensor).
    """
    assert q.is_cuda and k.is_cuda
    _, S_q, _, D = q.shape
    _, S_k, _, _ = k.shape
    scale = float(softmax_scale) if softmax_scale is not None else 1.0 / math.sqrt(D)

    n_q = triton.cdiv(S_q, block_m)
    n_k = triton.cdiv(S_k, block_n)

    q_rep  = _block_mean(q, S_q, block_m, n_q)                       # [B, H, n_q, D] fp32
    k_rep  = _block_mean(k, S_k, block_n, n_k)                       # [B, H, n_k, D] fp32
    logits = torch.matmul(q_rep, (k_rep * scale).transpose(-1, -2))  # [B, H, n_q, n_k] fp32
    return _fused_softmax_topp(logits, topp_p)


def compute_meanqktopp_keep_mask_pytorch(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    topp_p: float = 0.90,
    softmax_scale: Optional[float] = None,
    block_m: int = 128,
    block_n: int = 128,
) -> torch.Tensor:
    """Reference PyTorch implementation (sort + scatter).  Slow at large n_k."""
    assert q.is_cuda and k.is_cuda
    _, S_q, _, D = q.shape
    _, S_k, _, _ = k.shape
    scale = float(softmax_scale) if softmax_scale is not None else 1.0 / math.sqrt(D)

    n_q = triton.cdiv(S_q, block_m)
    n_k = triton.cdiv(S_k, block_n)

    q_rep = _block_mean(q, S_q, block_m, n_q)
    k_rep = _block_mean(k, S_k, block_n, n_k)

    logits = torch.matmul(q_rep, k_rep.transpose(-1, -2)) * scale
    probs  = torch.softmax(logits.float(), dim=-1)

    sorted_p, sorted_idx = probs.sort(dim=-1, descending=True)
    n_keep = (sorted_p.cumsum(dim=-1) < topp_p).sum(dim=-1, keepdim=True) + 1
    n_keep = n_keep.clamp(max=n_k)

    rank        = torch.arange(n_k, device=q.device).view(1, 1, 1, n_k)
    keep_sorted = rank < n_keep
    keep        = torch.zeros_like(keep_sorted)
    keep.scatter_(-1, sorted_idx, keep_sorted)
    return keep


# ---------------------------------------------------------------------------
# Triton kernel: compact a boolean keep mask into sorted k-block index lists
# ---------------------------------------------------------------------------

@triton.heuristics({"BLOCK_N": lambda args: min(triton.next_power_of_2(args["n_k"]), 512)})
@triton.jit
def _mask_to_indices_kernel(
    KEEP,     # [B, H, n_q, n_k] uint8
    INDICES,  # [B, H, n_q, max_kept] int32, pre-filled with -1
    n_k,
    nheads,
    stride_kb, stride_kh, stride_kq, stride_kn,
    stride_ib, stride_ih, stride_iq, stride_im,
    BLOCK_N: tl.constexpr,
):
    """One program per (q_block, batch*head): stream-compact kept k-block indices.

    Loads BLOCK_N entries at a time, uses tl.cumsum to compute output positions in
    parallel, then scatter-stores — no branch divergence, no scalar loads.
    """
    pid_q  = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // nheads
    h = pid_bh % nheads

    keep_row = KEEP    + b * stride_kb + h * stride_kh + pid_q * stride_kq
    idx_row  = INDICES + b * stride_ib + h * stride_ih + pid_q * stride_iq

    out_pos = 0
    for start in range(0, n_k, BLOCK_N):
        offs  = start + tl.arange(0, BLOCK_N)
        valid = offs < n_k
        kept  = tl.load(keep_row + offs * stride_kn, mask=valid, other=0).to(tl.int32)
        # inclusive prefix sum -> each kept entry knows its output slot in this chunk
        cumsum    = tl.cumsum(kept, axis=0)
        positions = out_pos + cumsum - 1           # 0-indexed global output position
        tl.store(
            idx_row + positions * stride_im,
            offs.to(tl.int32),
            mask=(kept > 0) & valid,               # only write for kept entries
        )
        out_pos += tl.sum(kept, axis=0)


def keep_to_kv_indices(keep: torch.Tensor) -> torch.Tensor:
    """Convert keep[B, H, n_q, n_k] bool mask to kv_indices[B, H, n_q, max_kept] int32.

    Kept k-block indices are in ascending order; unused slots are -1.
    """
    B, H, n_q, n_k = keep.shape
    max_kept = max(int(keep.sum(dim=-1).max().item()), 1)

    indices = keep.new_full((B, H, n_q, max_kept), -1, dtype=torch.int32)
    _mask_to_indices_kernel[(n_q, B * H)](
        keep.to(torch.uint8).contiguous(),
        indices,
        n_k,
        H,
        keep.stride(0), keep.stride(1), keep.stride(2), keep.stride(3),
        indices.stride(0), indices.stride(1), indices.stride(2), indices.stride(3),
    )
    return indices


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def _run_tests():
    D = torch.device("cuda")

    def check(cond, msg):
        status = "PASS" if cond else "FAIL"
        print(f"  [{status}] {msg}")
        return cond

    all_ok = True

    # --- _block_mean ---
    print("_block_mean")

    # exact fit: S=32, block=16 -> no padding needed
    x = torch.arange(32, dtype=torch.float32, device=D).view(1, 32, 1, 1).expand(1, 32, 2, 4).contiguous()
    out = _block_mean(x, S=32, block=16, n_blocks=2)
    assert out.shape == (1, 2, 2, 4)
    expected_block0 = torch.arange(16, dtype=torch.float32, device=D).mean()
    expected_block1 = torch.arange(16, 32, dtype=torch.float32, device=D).mean()
    all_ok &= check(torch.allclose(out[0, 0, 0, 0], expected_block0), "block0 mean correct")
    all_ok &= check(torch.allclose(out[0, 0, 1, 0], expected_block1), "block1 mean correct")

    # partial last block: S=20, block=16 -> last block has 4 real tokens
    x = torch.ones(1, 20, 1, 1, dtype=torch.float32, device=D) * 2.0
    out = _block_mean(x, S=20, block=16, n_blocks=2)
    all_ok &= check(torch.allclose(out[0, 0, 0, 0], torch.tensor(2.0, device=D)), "full block mean=2")
    all_ok &= check(torch.allclose(out[0, 0, 1, 0], torch.tensor(2.0, device=D)), "partial block mean=2 (not diluted by zeros)")

    # --- compute_meanqktopp_keep_mask ---
    print("compute_meanqktopp_keep_mask")
    cases = [
        # B   H  S_q  S_k   D  blk_m blk_n  topp_p  dtype
        (1,  1,  64,  64,  64,   16,   16,   0.90, torch.float16),   # basic
        (2,  4, 128, 128,  64,   16,   16,   0.90, torch.float16),   # batched
        (1,  2,  48,  64,  64,   16,   16,   0.75, torch.float16),   # S_q != S_k, non-multiple
        (1, 12, 500, 500, 128,   16,   16,   0.90, torch.bfloat16),  # large, non-divisible
        (1,  1,  16,  16,  32,   16,   16,   1.00, torch.float16),   # topp=1 -> all kept
    ]
    for B, H, S_q, S_k, d, bm, bn, p, dtype in cases:
        q = torch.randn(B, S_q, H, d, device=D, dtype=dtype)
        k = torch.randn(B, S_k, H, d, device=D, dtype=dtype)
        keep = compute_meanqktopp_keep_mask(q, k, topp_p=p, block_m=bm, block_n=bn)

        n_q = triton.cdiv(S_q, bm)
        n_k = triton.cdiv(S_k, bn)
        tag = f"B={B} H={H} Sq={S_q} Sk={S_k} d={d} blk={bm}x{bn} p={p}"

        all_ok &= check(keep.shape == (B, H, n_q, n_k), f"shape {tag}")
        all_ok &= check(keep.dtype == torch.bool, f"dtype bool {tag}")
        all_ok &= check(bool(keep.any(dim=-1).all()), f">=1 k-block kept per q-block {tag}")

        if p == 1.0:
            all_ok &= check(bool(keep.all()), f"topp=1 keeps everything {tag}")

        # verify covered probability mass >= topp_p for each (b,h,q_block) row
        scale = 1.0 / math.sqrt(d)
        q_rep = _block_mean(q, S=S_q, block=bm, n_blocks=n_q)
        k_rep = _block_mean(k, S=S_k, block=bn, n_blocks=n_k)
        probs = torch.softmax(torch.matmul(q_rep, k_rep.transpose(-1, -2)).float() * scale, dim=-1)
        covered = (probs * keep.float()).sum(dim=-1)  # [B, H, n_q]
        all_ok &= check(bool((covered >= p - 1e-4).all()), f"covered mass >= topp_p {tag}")

    # --- keep_to_kv_indices ---
    print("keep_to_kv_indices")

    # hand-crafted mask to check exact output
    keep = torch.zeros(1, 1, 2, 4, dtype=torch.bool, device=D)
    keep[0, 0, 0, 1] = True
    keep[0, 0, 0, 3] = True
    keep[0, 0, 1, 0] = True

    idx = keep_to_kv_indices(keep)
    all_ok &= check(idx.shape == (1, 1, 2, 2), f"index shape (1,1,2,2)")
    all_ok &= check(idx[0, 0, 0, 0].item() == 1 and idx[0, 0, 0, 1].item() == 3, "row0 indices = [1, 3]")
    all_ok &= check(idx[0, 0, 1, 0].item() == 0 and idx[0, 0, 1, 1].item() == -1, "row1 indices = [0, -1]")

    # indices must be ascending (no -1s before valid indices)
    q = torch.randn(2, 64, 4, 32, device=D, dtype=torch.float16)
    k = torch.randn(2, 64, 4, 32, device=D, dtype=torch.float16)
    keep = compute_meanqktopp_keep_mask(q, k, topp_p=0.8, block_m=16, block_n=16)
    idx = keep_to_kv_indices(keep)
    valid = idx >= 0
    # wherever two consecutive valid indices exist, second must be larger
    consec_valid = valid[..., :-1] & valid[..., 1:]
    all_ok &= check(bool((idx[..., 1:][consec_valid] > idx[..., :-1][consec_valid]).all()), "indices are ascending")
    # indices marked valid in idx match positions where keep=True
    for b in range(2):
        for h in range(4):
            for qi in range(keep.shape[2]):
                kept_set  = set(keep[b, h, qi].nonzero(as_tuple=True)[0].tolist())
                idx_set   = set(idx[b, h, qi][idx[b, h, qi] >= 0].tolist())
                all_ok &= check(kept_set == idx_set, f"idx matches keep b={b} h={h} qi={qi}")

    print(f"\n{'ALL PASS' if all_ok else 'SOME FAILED'}")


def _run_benchmarks():
    from triton.testing import do_bench

    D    = torch.device("cuda")
    dev  = torch.cuda.get_device_name(0)
    print(f"\nBenchmark — {dev}")

    # -----------------------------------------------------------------------
    # 1. compute_meanqktopp_keep_mask  (end-to-end, sweep seqlen)
    # -----------------------------------------------------------------------
    print("\n--- compute_meanqktopp_keep_mask (B=1, H=40, D=128, blk=32, topp=0.9) ---")
    print(f"{'seqlen':>8}  {'ms':>8}  {'n_q×n_k':>10}  {'density':>8}")
    for S in [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 75600]:
        B, H, d, bm, bn = 1, 40, 128, 32, 32
        q = torch.randn(B, S, H, d, device=D, dtype=torch.bfloat16)
        k = torch.randn(B, S, H, d, device=D, dtype=torch.bfloat16)

        ms = do_bench(lambda: compute_meanqktopp_keep_mask(q, k, topp_p=0.9, block_m=bm, block_n=bn))

        keep = compute_meanqktopp_keep_mask(q, k, topp_p=0.9, block_m=bm, block_n=bn)
        n_q, n_k = keep.shape[2], keep.shape[3]
        density = keep.float().mean().item()
        print(f"{S:>8}  {ms:>8.3f}  {n_q:>4}×{n_k:<4}  {density:>8.3f}")

    # -----------------------------------------------------------------------
    # 2. Stage breakdown at a fixed size
    # -----------------------------------------------------------------------
    print("\n--- Stage breakdown (B=1, H=40, S=75600, D=128, blk=32, topp=0.9) ---")
    B, H, S, d, bm, bn = 1, 40, 75600, 128, 32, 32
    q = torch.randn(B, S, H, d, device=D, dtype=torch.bfloat16)
    k = torch.randn(B, S, H, d, device=D, dtype=torch.bfloat16)
    n_q = triton.cdiv(S, bm)
    n_k = triton.cdiv(S, bn)

    ms_total = do_bench(lambda: compute_meanqktopp_keep_mask(q, k, topp_p=0.9, block_m=bm, block_n=bn))
    ms_qmean = do_bench(lambda: _block_mean(q, S, bm, n_q))
    ms_kmean = do_bench(lambda: _block_mean(k, S, bn, n_k))
    ms_attn  = ms_total - ms_qmean - ms_kmean  # matmul + softmax + top-p remainder

    keep = compute_meanqktopp_keep_mask(q, k, topp_p=0.9, block_m=bm, block_n=bn)
    ms_idx = do_bench(lambda: keep_to_kv_indices(keep))

    total = ms_qmean + ms_kmean + ms_attn + ms_idx
    print(f"  block_mean Q    : {ms_qmean:6.3f} ms")
    print(f"  block_mean K    : {ms_kmean:6.3f} ms")
    print(f"  matmul+sfmx+topp: {ms_attn:6.3f} ms")
    print(f"  keep_to_kv_idx  : {ms_idx:6.3f} ms")
    print(f"  total (sum)     : {total:6.3f} ms")

    # -----------------------------------------------------------------------
    # 3. keep_to_kv_indices  sweep seqlen
    # -----------------------------------------------------------------------
    print("\n--- keep_to_kv_indices (B=1, H=40, D=128, blk=32, topp=0.9) ---")
    print(f"{'seqlen':>8}  {'ms':>8}  {'max_kept':>9}")
    for S in [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 75600]:
        B, H, d, bm, bn = 1, 40, 128, 32, 32
        q = torch.randn(B, S, H, d, device=D, dtype=torch.bfloat16)
        k = torch.randn(B, S, H, d, device=D, dtype=torch.bfloat16)
        keep = compute_meanqktopp_keep_mask(q, k, topp_p=0.9, block_m=bm, block_n=bn)
        ms = do_bench(lambda: keep_to_kv_indices(keep))
        max_kept = int(keep.sum(dim=-1).max().item())
        print(f"{S:>8}  {ms:>8.3f}  {max_kept:>9}")


if __name__ == "__main__":
    import sys
    if "--bench" in sys.argv:
        _run_benchmarks()
    else:
        _run_tests()
