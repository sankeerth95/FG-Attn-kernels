"""Correctness test for sliced attention with gathered K/V (kv_indices, no paging).

Each query tile of 128 rows attends to the keys in its kept slices. The reference is dense fp32
attention with every key outside the tile's kept slices masked out; tiles that keep nothing must
produce zeros.
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blocksparse_attn_fa3 import _fa3_sliced_forward, _kv_lengths_from_kv_indices
from triton_blocksparse import keep_to_kv_indices

Q_TILE = 128


def reference(q, k, v, keep, slice_size, scale):
    """q, k, v: [B, S, H, D]; keep: [B, H, n_q, n_slices] -> [B, Sq, H, D] in fp32."""
    B, Sq, H, D = q.shape
    Sk = k.shape[1]
    # keep[b, h, i // Q_TILE, j // slice_size] for query i, key j
    mask = keep.bool().repeat_interleave(Q_TILE, dim=2)[:, :, :Sq]
    mask = mask.repeat_interleave(slice_size, dim=3)[..., :Sk]
    s = torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float()) * scale
    s = s.masked_fill(~mask, float("-inf"))
    p = torch.softmax(s, dim=-1).nan_to_num(0.0)  # rows with no keys -> 0
    return torch.einsum("bhqk,bkhd->bqhd", p, v.float())


def run_case(B, H, Sq, Sk, slice_size, density, *, shuffle=False, empty_tile=False, lpt=False, seed=0):
    torch.manual_seed(seed)
    dev, dt, D = "cuda", torch.bfloat16, 128
    q = torch.randn(B, Sq, H, D, device=dev, dtype=dt)
    k = torch.randn(B, Sk, H, D, device=dev, dtype=dt)
    v = torch.randn(B, Sk, H, D, device=dev, dtype=dt)
    n_q = math.ceil(Sq / Q_TILE)
    n_s = math.ceil(Sk / slice_size)
    keep = (torch.rand(B, H, n_q, n_s, device=dev) < density).to(torch.uint8)
    keep[..., -1] = 1  # always include the (possibly partial) last slice
    if empty_tile:
        keep[0, 0, 0] = 0
    kv_indices = keep_to_kv_indices(keep)
    if shuffle:  # order of the kept slices must not matter
        n_valid = keep.sum(-1, keepdim=True)
        perm = torch.rand(kv_indices.shape, device=dev).masked_fill(
            torch.arange(kv_indices.shape[-1], device=dev) >= n_valid, 2.0).argsort(-1)
        kv_indices = kv_indices.gather(-1, perm).contiguous()
    kv_lengths = _kv_lengths_from_kv_indices(kv_indices, Sk=Sk, slice_size=slice_size)
    scale = D ** -0.5

    out = _fa3_sliced_forward(q, k, v, kv_indices, kv_lengths, kv_slice_size=slice_size, sm_scale=scale, lpt_schedule=lpt)
    ref = reference(q, k, v, keep, slice_size, scale)
    err = (out.float() - ref).abs()
    ok = err.max().item() < 2e-2 and not out.isnan().any().item()
    if empty_tile:
        ok = ok and out[0, :Q_TILE, 0].abs().max().item() == 0
    tag = f"B={B} H={H} Sq={Sq} Sk={Sk} slice={slice_size} dens={density}" + (" shuffled" if shuffle else "") + (" empty-tile" if empty_tile else "") + (" lpt" if lpt else "")
    print(f"  [{'PASS' if ok else 'FAIL'}] {tag:62s} max|err|={err.max().item():.4f} mean={err.mean().item():.5f}")
    return ok


def main():
    cases = [
        dict(B=1, H=2, Sq=1024, Sk=1024, slice_size=64, density=0.3),
        dict(B=2, H=3, Sq=1024, Sk=2048, slice_size=32, density=0.5),
        dict(B=1, H=2, Sq=512, Sk=1024, slice_size=16, density=0.3),
        dict(B=1, H=2, Sq=512, Sk=1024, slice_size=8, density=0.5),
        dict(B=1, H=2, Sq=512, Sk=1024, slice_size=1, density=0.2),    # token granularity
        dict(B=1, H=2, Sq=512, Sk=1024, slice_size=128, density=0.5),
        dict(B=1, H=2, Sq=512, Sk=1056, slice_size=48, density=0.4),   # slices straddle 128-row tiles
        dict(B=1, H=2, Sq=700, Sk=1000, slice_size=64, density=0.4),   # partial q tile, partial last slice
        dict(B=1, H=2, Sq=512, Sk=2048, slice_size=32, density=1.0),   # all kept == dense
        dict(B=2, H=2, Sq=512, Sk=1024, slice_size=32, density=0.4, shuffle=True),
        dict(B=1, H=2, Sq=512, Sk=1024, slice_size=64, density=0.3, empty_tile=True),
    ]
    print("Sliced attention (gathered K/V) vs fp32 reference")
    results = [run_case(**c, lpt=lpt) for lpt in (False, True) for c in cases]
    print(f"\n{sum(results)}/{len(results)} passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
