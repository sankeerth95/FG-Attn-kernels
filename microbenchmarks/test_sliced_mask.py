"""Correctness of sliced attention from the slice bitmask (kv_mask, converted to slice indices in the kernel).

Checks against the fp32 reference, and that the output is bit-identical to kv_indices mode with the indices
built from the same mask (the in-kernel conversion must produce the same packed key sequence).
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blocksparse_attn_fa3 import _fa3_sliced_forward, _fa3_sliced_mask_forward, _kv_lengths_from_kv_indices
from test_sliced_gather import Q_TILE, reference
from triton_blocksparse import keep_to_kv_indices


def run_case(B, H, Sq, Sk, slice_size, density, *, empty_tile=False, mask_dtype=torch.uint8, pass_lengths=False,
             lpt=False, check_ref=True, seed=0):
    torch.manual_seed(seed)
    dev, dt, D = "cuda", torch.bfloat16, 128
    q, k, v = (torch.randn(B, S, H, D, device=dev, dtype=dt) for S in (Sq, Sk, Sk))
    keep = (torch.rand(B, H, math.ceil(Sq / Q_TILE), math.ceil(Sk / slice_size), device=dev) < density).to(torch.uint8)
    keep[..., -1] = 1
    if empty_tile:
        keep[0, 0, 0] = 0
    kv_indices = keep_to_kv_indices(keep)
    kv_lengths = _kv_lengths_from_kv_indices(kv_indices, Sk=Sk, slice_size=slice_size)
    scale = D ** -0.5

    out = _fa3_sliced_mask_forward(q, k, v, keep.to(mask_dtype), kv_lengths if (pass_lengths or lpt) else None,
                                   kv_slice_size=slice_size, sm_scale=scale, lpt_schedule=lpt)
    out_idx = _fa3_sliced_forward(q, k, v, kv_indices, kv_lengths, kv_slice_size=slice_size, sm_scale=scale)
    same = torch.equal(out, out_idx)
    err = (out.float() - reference(q, k, v, keep, slice_size, scale)).abs().max().item() if check_ref else float("nan")
    ok = same and (not check_ref or err < 2e-2) and not out.isnan().any().item()
    tag = (f"B={B} H={H} Sq={Sq} Sk={Sk} slice={slice_size} dens={density}" + (" empty-tile" if empty_tile else "")
           + (" bool" if mask_dtype == torch.bool else "") + (" +kv_lengths" if pass_lengths else "") + (" lpt" if lpt else ""))
    print(f"  [{'PASS' if ok else 'FAIL'}] {tag:70s} identical_to_kv_indices={same} max|err|={err:.4f}")
    return ok


def main():
    cases = [
        dict(B=1, H=2, Sq=1024, Sk=1024, slice_size=64, density=0.3),
        dict(B=2, H=3, Sq=1024, Sk=2048, slice_size=32, density=0.5),
        dict(B=1, H=2, Sq=512, Sk=1024, slice_size=16, density=0.3),
        dict(B=1, H=2, Sq=512, Sk=1024, slice_size=8, density=0.5),
        dict(B=1, H=2, Sq=512, Sk=1024, slice_size=1, density=0.2),
        dict(B=1, H=2, Sq=512, Sk=1024, slice_size=128, density=0.5),
        dict(B=1, H=2, Sq=512, Sk=1056, slice_size=48, density=0.4),
        dict(B=1, H=2, Sq=700, Sk=1000, slice_size=64, density=0.4),
        dict(B=2, H=4, Sq=4000, Sk=5000, slice_size=32, density=0.3),
        dict(B=1, H=3, Sq=3333, Sk=2777, slice_size=1, density=0.2),
        dict(B=1, H=2, Sq=129, Sk=130, slice_size=16, density=0.5),
        dict(B=1, H=2, Sq=512, Sk=2048, slice_size=32, density=1.0),
        dict(B=1, H=2, Sq=512, Sk=2048, slice_size=32, density=0.02),   # long runs of empty chunks
        dict(B=1, H=2, Sq=512, Sk=1024, slice_size=64, density=0.3, empty_tile=True),
        dict(B=1, H=2, Sq=512, Sk=1024, slice_size=32, density=0.3, mask_dtype=torch.bool),
        dict(B=1, H=2, Sq=512, Sk=1024, slice_size=32, density=0.3, pass_lengths=True),
        dict(B=2, H=3, Sq=1024, Sk=2048, slice_size=32, density=0.5, lpt=True),
        dict(B=1, H=12, Sq=32768, Sk=32768, slice_size=32, density=0.3, check_ref=False),  # benchmark size
        dict(B=1, H=12, Sq=32768, Sk=32768, slice_size=8, density=0.1, check_ref=False),
    ]
    print("Sliced attention from kv_mask vs fp32 reference and kv_indices mode")
    results = [run_case(**c) for c in cases]
    print(f"\n{sum(results)}/{len(results)} passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
