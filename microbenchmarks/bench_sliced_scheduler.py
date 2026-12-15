"""Sliced attention throughput under load imbalance: no scheduler vs the persistent LPT scheduler.

Masks as in FG-Attn Fig. 8: the number of kept key blocks of the query tiles ramps linearly around
density * n_k with relative spread `skew` (skew=0: every tile attends to the same number of keys),
randomly permuted over the query tiles of each head. 128-query tiles, gathered K/V (kv_indices).
"""
import argparse
import math
import os
import statistics
import sys

import torch
from triton.testing import do_bench

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blocksparse_attn_fa3 import _fa3_sliced_forward, _kv_lengths_from_kv_indices
from compare_with_flashinfer import _make_skewed_blocks
from triton_blocksparse import keep_to_kv_indices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--seqlen", type=int, default=32768)
    ap.add_argument("--k-block", type=int, default=32)
    ap.add_argument("--densities", default="0.1,0.2,0.3,0.4,0.5")
    ap.add_argument("--skews", default="0.0,0.2,0.4,0.6")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--rep", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()

    torch.manual_seed(0)
    B, H, S, D, kb = 1, args.heads, args.seqlen, 128, args.k_block
    dev, dt = "cuda", torch.bfloat16
    q, k, v = (torch.randn(B, S, H, D, device=dev, dtype=dt) for _ in range(3))
    n_q, n_k = math.ceil(S / 128), S // kb
    scale = D ** -0.5

    print(f"{torch.cuda.get_device_name()}  B={B} H={H} S={S} D={D} bf16, 128x{kb} slices, TFLOP/s on kept keys")
    print(f"{'skew':>5} {'dens':>5} {'no sched':>9} {'q-order':>8} {'LPT':>8} {'LPT gain':>9}")
    for skew in map(float, args.skews.split(",")):
        for dens in map(float, args.densities.split(",")):
            if dens * (1 + skew) > 1:  # the longest tiles would need more than all keys
                continue
            keep, _ = _make_skewed_blocks(B=B, H=H, n_q=n_q, n_k=n_k, density=dens, skew=skew, device=dev, order="random")
            kv_indices = keep_to_kv_indices(keep)
            kv_lengths = _kv_lengths_from_kv_indices(kv_indices, Sk=S, slice_size=kb)
            # the previous approach: longest-first order of the tiles of each head, round-robin over CTAs
            q_order = kv_lengths.argsort(dim=-1, descending=True).to(torch.int32).contiguous()
            flops = 4.0 * D * q.shape[1] / n_q * kv_lengths.sum().item()  # 2 GEMMs, (128 queries) x (kept keys) per tile

            variants = {
                "none": lambda: _fa3_sliced_forward(q, k, v, kv_indices, kv_lengths, kv_slice_size=kb, sm_scale=scale),
                "qorder": lambda: _fa3_sliced_forward(q, k, v, kv_indices, kv_lengths, q_order, kv_slice_size=kb, sm_scale=scale),
                "lpt": lambda: _fa3_sliced_forward(q, k, v, kv_indices, kv_lengths, kv_slice_size=kb, sm_scale=scale, lpt_schedule=True),
            }
            ref = variants["none"]()
            for name in ("qorder", "lpt"):
                assert torch.equal(variants[name](), ref), name
            times = {name: [] for name in variants}
            for r in range(args.rounds):  # interleave so clock drift hits all variants equally
                for name in (list(variants) if r % 2 == 0 else list(reversed(variants))):
                    times[name].append(do_bench(variants[name], warmup=args.warmup, rep=args.rep))
            tflops = {name: flops / (statistics.median(t) * 1e-3) / 1e12 for name, t in times.items()}
            print(f"{skew:>5.2f} {dens:>5.2f} {tflops['none']:>9.1f} {tflops['qorder']:>8.1f} {tflops['lpt']:>8.1f} "
                  f"{tflops['lpt'] / tflops['none']:>8.2f}x")


if __name__ == "__main__":
    main()
