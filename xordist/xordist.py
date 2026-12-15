import os
# os.environ['CUDA_HOME']="/usr/local/cuda-12.9"
# os.environ['TORCH_CUDA_ARCH_LIST']="8.9"
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from torch.utils.cpp_extension import load

_ext_dir = os.path.dirname(os.path.abspath(__file__))
_gm_ext = load(
    name="greedy_matching_ext",
    sources=[os.path.join(_ext_dir, "greedy_matching.cu")],
    verbose=False,
)



def ref_hamming(mask: torch.Tensor) -> torch.Tensor:
    x = mask.to(torch.uint8)
    diff = x[:, None, :] ^ x[None, :, :]
    return diff.sum(-1).to(torch.int32)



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
def _xor_dist_kernel(packed_ptr, dist_ptr, N, W, BI: tl.constexpr, BJ: tl.constexpr):
    ii  = tl.program_id(0) * BI + tl.arange(0, BI)
    jj  = tl.program_id(1) * BJ + tl.arange(0, BJ)
    acc = tl.zeros((BI, BJ), dtype=tl.int32)
    for w in range(W):
        pi = tl.load(packed_ptr + ii * W + w, mask=ii < N, other=0)
        pj = tl.load(packed_ptr + jj * W + w, mask=jj < N, other=0)
        x  = pi[:, None] ^ pj[None, :]
        acc += libdevice.popc(x)
    tl.store(dist_ptr + ii[:, None] * N + jj[None, :], acc,
             mask=(ii[:, None] < N) & (jj[None, :] < N))


def xor_dist_packedmask(packed_mask: torch.Tensor) -> torch.Tensor:
    """[N, W] int32 → [N, N] int32 pairwise Hamming distances."""
    N   = packed_mask.shape[0]
    dist = torch.empty(N, N, dtype=torch.int32, device=packed_mask.device)
    BN = 128
    _xor_dist_kernel[(triton.cdiv(N, BN), triton.cdiv(N, BN))](
        packed_mask, dist, N, packed_mask.shape[1], BN, BN)
    return dist


def xor_dist(mask: torch.Tensor) -> torch.Tensor:
    """[N, S] bool → [N, N] int32 pairwise Hamming distances."""
    return xor_dist_packedmask(pack_mask(mask))


@triton.jit
def _xor_dist_tile_kernel(packed_rows_ptr, packed_cols_ptr, dist_ptr,
                           N, Ncols, W, BI: tl.constexpr, BJ: tl.constexpr):
    """Compute [N, Ncols] Hamming distance tile between rows and a column subset."""
    ii = tl.program_id(0) * BI + tl.arange(0, BI)
    jj = tl.program_id(1) * BJ + tl.arange(0, BJ)
    acc = tl.zeros((BI, BJ), dtype=tl.int32)
    for w in range(W):
        pi = tl.load(packed_rows_ptr + ii * W + w, mask=ii < N,     other=0)
        pj = tl.load(packed_cols_ptr + jj * W + w, mask=jj < Ncols, other=0)
        acc += libdevice.popc(pi[:, None] ^ pj[None, :])
    tl.store(dist_ptr + ii[:, None] * Ncols + jj[None, :], acc,
             mask=(ii[:, None] < N) & (jj[None, :] < Ncols))


def xor_topk(mask: torch.Tensor, k: int, BJ: int = 1024):
    """
    [N, S] bool → (values [N, k], indices [N, k]) int32 nearest neighbors by Hamming distance.
    Peak memory: O(N * BJ) instead of O(N^2).
    """
    packed = pack_mask(mask)
    N, W   = packed.shape
    BN     = 128

    best_vals: torch.Tensor | None = None
    best_idxs: torch.Tensor | None = None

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

        # Prune to k so accumulated width stays bounded at k + BJ
        k_cur = min(k, best_vals.shape[1])
        bv, bi_local = torch.topk(best_vals, k=k_cur, largest=False)
        best_vals = bv
        best_idxs = best_idxs.gather(1, bi_local)

    return best_vals, best_idxs.to(torch.int32)



def greedy_matching_gpu(dists_topk_indices, G: int) -> torch.Tensor:
    """Returns group_id: int32 [N], group_id[i] = which group node i belongs to."""
    return _gm_ext.greedy_matching(dists_topk_indices.to(torch.int32).contiguous(), G)

def greedy_matching_cpu(dists_topk_indices, G: int) -> torch.Tensor:
    """Returns group_id: int32 [N], group_id[i] = which group node i belongs to."""
    return _gm_ext.greedy_grouping_cpu(dists_topk_indices, G)
 

if __name__ == "__main__":
    torch.manual_seed(0)
    mask = torch.randint(0, 2, (75, 155), dtype=torch.bool, device="cuda")
    assert torch.allclose(xor_dist(mask), ref_hamming(mask)), "Correctness check failed!"
    print("xor_dist correctness OK")

    # correctness check for xor_topk
    for N, S, k in [(75, 155, 10), (256, 64, 32), (1000, 128, 50)]:
        mask = torch.randint(0, 2, (N, S), dtype=torch.bool, device="cuda")
        ref_vals, ref_idx = torch.topk(xor_dist(mask), k=k, largest=False)
        topk_vals, topk_idx = xor_topk(mask, k=k)
        assert torch.allclose(topk_vals, ref_vals), f"values mismatch N={N} S={S} k={k}"
        # indices may differ for ties, so check via re-gathering distances
        gathered = xor_dist(mask).gather(1, topk_idx.to(torch.int64))
        assert torch.allclose(gathered, ref_vals), f"distances mismatch N={N} S={S} k={k}"
        print(f"  xor_topk N={N} S={S} k={k} OK")
    print("xor_topk correctness OK")


    # xortopk memory test
    N, S = 40 * 75600 // 32, 75600//32
    mask = torch.randint(0, 2, (N, S), dtype=torch.bool, device="cuda")
    try:
        topk_vals, topk_idx = xor_topk(mask, k=128)
        print("xor_topk memory test passed")
    except RuntimeError as e:
        print("xor_topk memory test failed:", e)

    # xor memory test
    N, S = 40 * 75600 // 32, 75600//32
    mask = torch.randint(0, 2, (N, S), dtype=torch.bool, device="cuda")
    try:
        dists = xor_dist(mask)
        print("xor_dist memory test passed")
    except RuntimeError as e:
        print("xor_dist memory test failed:", e)


