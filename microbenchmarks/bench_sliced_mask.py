"""Sliced attention from the bitmask (in-kernel conversion) vs kv_indices (converted by a separate kernel first).

kv_indices path = keep_to_kv_indices + kv_lengths (planning) + attention kernel.
kv_mask path    = attention kernel only (it converts the bitmask and counts the keys itself).
"""
import argparse
import math
import os
import statistics
import sys

import torch
from triton.testing import do_bench

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blocksparse_attn_fa3 import _fa3_sliced_forward, _fa3_sliced_mask_forward, _kv_lengths_from_kv_indices
from triton_blocksparse import keep_to_kv_indices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--seqlen", type=int, default=32768)
    ap.add_argument("--k-blocks", default="64,32,16,8,1")
    ap.add_argument("--densities", default="0.1,0.3,0.5")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--rep", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()

    torch.manual_seed(0)
    B, H, S, D = 1, args.heads, args.seqlen, 128
    q, k, v = (torch.randn(B, S, H, D, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    scale = D ** -0.5
    print(f"{torch.cuda.get_device_name()}  B={B} H={H} S={S} D={D} bf16, 128-query tiles (times in ms)")
    print(f"{'k_block':>7} {'dens':>5} | {'idx plan':>8} {'idx kernel':>10} {'idx total':>9} | {'mask kernel':>11} | "
          f"{'mask/idx kernel':>15} {'speedup vs idx total':>21}")
    for kb in map(int, args.k_blocks.split(",")):
        for dens in map(float, args.densities.split(",")):
            keep = (torch.rand(B, H, math.ceil(S / 128), math.ceil(S / kb), device="cuda") < dens).to(torch.uint8)
            keep[..., 0] = 1

            def plan():
                idx = keep_to_kv_indices(keep)
                return idx, _kv_lengths_from_kv_indices(idx, Sk=S, slice_size=kb)
            kv_indices, kv_lengths = plan()
            variants = {
                "plan": plan,
                "idx": lambda: _fa3_sliced_forward(q, k, v, kv_indices, kv_lengths, kv_slice_size=kb, sm_scale=scale),
                "mask": lambda: _fa3_sliced_mask_forward(q, k, v, keep, kv_slice_size=kb, sm_scale=scale),
            }
            assert torch.equal(variants["mask"](), variants["idx"]())
            t = {n: [] for n in variants}
            for r in range(args.rounds):
                for n in (list(variants) if r % 2 == 0 else list(reversed(variants))):
                    t[n].append(do_bench(variants[n], warmup=args.warmup, rep=args.rep))
            t = {n: statistics.median(x) for n, x in t.items()}
            total = t["plan"] + t["idx"]
            print(f"{kb:>7} {dens:>5.2f} | {t['plan']:>8.3f} {t['idx']:>10.3f} {total:>9.3f} | {t['mask']:>11.3f} | "
                  f"{t['mask'] / t['idx']:>14.3f}x {total / t['mask']:>20.2f}x")


if __name__ == "__main__":
    main()
