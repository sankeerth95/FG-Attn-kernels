"""Kernel time of sliced attention: gathered K/V (kv_indices) vs the paged-KV formulation.

Same random block mask for both; 128-query tiles (no query merging), so this isolates the K/V load path.
"""
import argparse
import math
import statistics
import os
import sys

import torch
from triton.testing import do_bench

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blocksparse_attn_fa3 import (
    _fa3_paged_sliced_forward,
    _fa3_sliced_forward,
    _kv_blocks_to_page_table,
    _kv_lengths_from_kv_indices,
    _prepare_fa3_block_layouts,
)
from triton_blocksparse import keep_to_kv_indices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--seqlen", type=int, default=32768)
    ap.add_argument("--k-blocks", default="64,32,16,8")
    ap.add_argument("--densities", default="0.3,0.5")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--rep", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--layout", choices=["bshd", "bhsd"], default="bshd",
                    help="memory layout of q/k/v given to the gather kernel (always passed as [B, S, H, D] views)")
    args = ap.parse_args()

    torch.manual_seed(0)
    B, H, S, D = 1, args.heads, args.seqlen, 128
    dev, dt = "cuda", torch.bfloat16
    q = torch.randn(B, H, S, D, device=dev, dtype=dt)
    k = torch.randn(B, H, S, D, device=dev, dtype=dt)
    v = torch.randn(B, H, S, D, device=dev, dtype=dt)
    if args.layout == "bshd":
        q_bshd, k_bshd, v_bshd = (x.permute(0, 2, 1, 3).contiguous() for x in (q, k, v))
    else:  # head-major memory, same as the paged formulation's K/V pool
        q_bshd, k_bshd, v_bshd = (x.permute(0, 2, 1, 3) for x in (q, k, v))
    scale = D ** -0.5
    n_q = math.ceil(S / 128)

    print(f"{torch.cuda.get_device_name()}  B={B} H={H} S={S} D={D} bf16, 128-query tiles, gather layout {args.layout}")
    print(f"{'k_block':>7} {'dens':>5} {'paged ms':>9} {'gather ms':>10} {'speedup':>8} {'max|diff|':>10}")
    for kb in map(int, args.k_blocks.split(",")):
        q_fa3, k_pool, v_pool = _prepare_fa3_block_layouts(q, k, v, Sk=S, k_blocksz=kb)
        for dens in map(float, args.densities.split(",")):
            keep = (torch.rand(B, H, n_q, S // kb, device=dev) < dens).to(torch.uint8)
            keep[..., 0] = 1
            kv_indices = keep_to_kv_indices(keep)
            page_idx, lengths_paged = _kv_blocks_to_page_table(kv_indices, B=B, H=H, Sk=S, k_blocksz=kb, device=dev)
            lengths = _kv_lengths_from_kv_indices(kv_indices, Sk=S, slice_size=kb)

            paged = lambda: _fa3_paged_sliced_forward(q_fa3, k_pool, v_pool, page_idx, lengths_paged, sm_scale=scale)
            gather = lambda: _fa3_sliced_forward(q_bshd, k_bshd, v_bshd, kv_indices, lengths, kv_slice_size=kb, sm_scale=scale)
            diff = (paged().float() - gather().float()).abs().max().item()
            # interleave and alternate the order so clock/thermal drift hits both equally
            t_p, t_g = [], []
            for r in range(args.rounds):
                for name in (("paged", "gather") if r % 2 == 0 else ("gather", "paged")):
                    if name == "paged":
                        t_p.append(do_bench(paged, warmup=args.warmup, rep=args.rep))
                    else:
                        t_g.append(do_bench(gather, warmup=args.warmup, rep=args.rep))
            t_paged, t_gather = statistics.median(t_p), statistics.median(t_g)
            print(f"{kb:>7} {dens:>5.2f} {t_paged:>9.3f} {t_gather:>10.3f} {t_paged / t_gather:>7.2f}x {diff:>10.4f}")


if __name__ == "__main__":
    main()
