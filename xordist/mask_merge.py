import math
import os
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from torch.utils.cpp_extension import load

_ext_dir = os.path.dirname(os.path.abspath(__file__))
_nn_chain_ext = load(
    name="nn_chain_ext",
    sources=[os.path.join(_ext_dir, "nn_chain.cpp")],
    extra_cflags=["-O3", "-fopenmp"],
    extra_ldflags=["-fopenmp"],
    verbose=False,
)


def pack_mask(mask: torch.Tensor) -> torch.Tensor:
    """[N, S] bool → [N, W] int32  (W = ceil(S/32))."""
    N, S = mask.shape
    W      = (S + 31) // 32
    padded = torch.zeros(N, W * 32, dtype=torch.bool, device=mask.device)
    padded[:, :S] = mask
    bits   = padded.reshape(N, W, 32).to(torch.int32)
    shifts = torch.arange(32, device=mask.device, dtype=torch.int32)
    return (bits << shifts).sum(-1).to(torch.int32)


@triton.jit
def _xor_dist_tile_kernel(packed_rows_ptr, packed_cols_ptr, dist_ptr,
                           N, Ncols, W, BI: tl.constexpr, BJ: tl.constexpr):
    ii = tl.program_id(0) * BI + tl.arange(0, BI)
    jj = tl.program_id(1) * BJ + tl.arange(0, BJ)
    acc = tl.zeros((BI, BJ), dtype=tl.int32)
    for w in range(W):
        pi = tl.load(packed_rows_ptr + ii * W + w, mask=ii < N,     other=0)
        pj = tl.load(packed_cols_ptr + jj * W + w, mask=jj < Ncols, other=0)
        acc += libdevice.popc(pi[:, None] ^ pj[None, :])
    tl.store(dist_ptr + ii[:, None] * Ncols + jj[None, :], acc,
             mask=(ii[:, None] < N) & (jj[None, :] < Ncols))


def xor_topk(mask: torch.Tensor, k: int, BJ: int = 1024) -> tuple:
    """[N, S] bool → (values [N, k], indices [N, k]) nearest neighbors by Hamming distance."""
    packed = pack_mask(mask)
    N, W   = packed.shape
    BN     = 128
    best_vals, best_idxs = None, None
    for j_start in range(0, N, BJ):
        Btile     = min(BJ, N - j_start)
        dist_tile = torch.empty(N, Btile, dtype=torch.int32, device=mask.device)
        _xor_dist_tile_kernel[(triton.cdiv(N, BN), triton.cdiv(Btile, BN))](
            packed, packed[j_start:j_start + Btile], dist_tile, N, Btile, W, BN, BN)
        col_idx = torch.arange(j_start, j_start + Btile, dtype=torch.int64, device=mask.device)
        if best_vals is None:
            best_vals = dist_tile
            best_idxs = col_idx.expand(N, -1).contiguous()
        else:
            best_vals = torch.cat([best_vals, dist_tile], dim=1)
            best_idxs = torch.cat([best_idxs, col_idx.expand(N, -1)], dim=1)
        k_cur = min(k, best_vals.shape[1])
        bv, bi_local = torch.topk(best_vals, k=k_cur, largest=False)
        best_vals = bv
        best_idxs = best_idxs.gather(1, bi_local)
    return best_vals, best_idxs.to(torch.int32)



@triton.jit
def _xor_dist_windowed_kernel(packed_ptr, dist_ptr, M, W, W_bits,
                               BW: tl.constexpr):
    """All within-window pairwise Hamming distances for all windows in one launch.
    grid = (num_windows, W//BW, W//BW).
    dist_ptr: [M_pad, W] where dist[i, j] = hamming(sorted[i], sorted[(i//W)*W + j]).
    """
    batch = tl.program_id(0)
    ii    = tl.program_id(1) * BW + tl.arange(0, BW)
    jj    = tl.program_id(2) * BW + tl.arange(0, BW)
    gi    = batch * W + ii
    gj    = batch * W + jj
    acc   = tl.zeros((BW, BW), dtype=tl.int32)
    for w in range(W_bits):
        pi = tl.load(packed_ptr + gi * W_bits + w, mask=(ii < W) & (gi < M), other=0)
        pj = tl.load(packed_ptr + gj * W_bits + w, mask=(jj < W) & (gj < M), other=0)
        acc += libdevice.popc(pi[:, None] ^ pj[None, :])
    tl.store(dist_ptr + gi[:, None] * W + jj[None, :], acc,
             mask=(ii[:, None] < W) & (jj[None, :] < W))


def _popcount_order(flat: torch.Tensor) -> torch.Tensor:
    """[M, S] bool → [M] long indices sorted by ascending popcount."""
    return flat.sum(-1).argsort()

def windowed_merge(kv_mask: torch.Tensor, cluster_size: int,
                   k: int = 32, window: int = 4096) -> torch.Tensor:
    """[B,H,N,S] bool → merged [G,S].
    Sorts rows by popcount, computes all within-window pairwise Hamming distances
    in a single batched kernel launch, then nn_chain merges.
    window must be a multiple of 64.
    """
    assert window % 128 == 0, "window must be a multiple of 128"
    B, H, N, S = kv_mask.shape
    assert (B * H * N) % cluster_size == 0
    flat = kv_mask.reshape(B * H * N, S)
    M    = flat.shape[0]

    order         = _popcount_order(flat)
    sorted_flat   = flat[order]
    sorted_packed = pack_mask(sorted_flat)
    W_bits        = sorted_packed.shape[1]

    num_windows = math.ceil(M / window)
    M_pad       = num_windows * window
    if M_pad > M:
        pad           = torch.zeros(M_pad - M, W_bits, dtype=torch.int32, device=flat.device)
        sorted_packed = torch.cat([sorted_packed, pad], dim=0)

    BW       = 128
    dist_all = torch.empty(M_pad, window, dtype=torch.int32, device=flat.device)
    _xor_dist_windowed_kernel[(num_windows, window // BW, window // BW)](
        sorted_packed, dist_all, M, window, W_bits, BW)

    dist_all.reshape(num_windows, window, window).diagonal(dim1=1, dim2=2).fill_(S + 1)

    k_cur    = min(k, window - 1)
    _, bl    = torch.topk(dist_all[:M], k=k_cur, largest=False)
    win_base = (torch.arange(M, device=flat.device) // window * window).unsqueeze(1)
    topk_idx = (win_base + bl).clamp(max=M - 1).to(torch.int32)

    nn_order_sorted = _nn_chain_ext.nn_chain_cpu(topk_idx.cpu()).to(flat.device)
    return sorted_flat[nn_order_sorted].reshape(-1, cluster_size, S).any(dim=1)



def consecutive_merge(kv_mask: torch.Tensor, cluster_size: int) -> torch.Tensor:
    """[B,H,N,S] bool → merged [G,S] by OR-ing every cluster_size consecutive q-block rows."""
    B, H, N, S = kv_mask.shape
    assert (B * H * N) % cluster_size == 0
    flat = kv_mask.reshape(B * H * N // cluster_size, cluster_size, S)
    return flat.any(dim=1)


def nn_chain_merge(kv_mask: torch.Tensor, cluster_size: int, k: int = 32) -> torch.Tensor:
    """[B,H,N,S] bool → merged [G,S].
    Builds a nearest-neighbor chain by XOR distance: from each row, jump to the
    closest unvisited row, then repeat. Consecutive merge on the resulting order
    guarantees each group contains maximally similar rows.
    """
    B, H, N, S = kv_mask.shape
    assert (B * H * N) % cluster_size == 0
    flat = kv_mask.reshape(B * H * N, S)
    M    = flat.shape[0]

    _, topk_idx = xor_topk(flat, k=min(k, M - 1))
    order_t     = _nn_chain_ext.nn_chain_cpu(topk_idx.cpu()).to(flat.device)
    sorted_flat = flat[order_t]
    return sorted_flat.reshape(-1, cluster_size, S).any(dim=1)


def mask_to_kvindices(mask: torch.Tensor) -> torch.Tensor:
    """[..., S] bool → [..., max_kv] int32, padded with last valid index."""
    *lead, S = mask.shape
    M      = math.prod(lead)
    flat   = mask.reshape(M, S)
    counts = flat.sum(-1)
    max_kv = int(counts.max().item())
    cum    = flat.long().cumsum(-1) - 1
    cols   = torch.arange(S, device=mask.device).unsqueeze(0).expand_as(flat)
    out    = torch.zeros(M, max_kv, dtype=torch.int32, device=mask.device)
    out.scatter_(1, cum.clamp(min=0) * flat.long(), cols.to(torch.int32) * flat.to(torch.int32))
    pos        = torch.arange(max_kv, device=mask.device).unsqueeze(0)
    last_valid = out.gather(1, (counts - 1).clamp(min=0).unsqueeze(1).expand_as(out).long())
    return out.where(pos < counts.unsqueeze(1), last_valid).reshape(*lead, max_kv)


