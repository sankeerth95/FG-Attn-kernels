import argparse
import json
import math
import os
import sys

import torch
import triton
from triton.testing import do_bench


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# flash-attention/ itself must not go on sys.path (its flash_attn/ would shadow xformers' probe)
sys.path.insert(0, os.path.join(ROOT, "flash-attention", "hopper"))
sys.path.insert(0, os.path.join(ROOT, "microbenchmarks"))

from blocksparse_attn_fa3 import (
    _fa3_paged_sliced_forward,
    _kv_blocks_to_page_table,
    _prepare_fa3_block_layouts,
)
from triton_blocksparse import keep_to_kv_indices


RESULT_KEYS = (
    "skew",
    "density",
    "effective_density",
    "fg_attn_tflops",
    "fg_attn_scheduler_tflops",
    "fg_attn_sorted_tflops",
    "fg_attn_sorted_scheduler_tflops",
    "flashinfer_tflops",
    "flashinfer_sorted_tflops",
)

RESULT_INDEX = {key: idx for idx, key in enumerate(RESULT_KEYS)}

PLOT_SERIES = (
    ("FG-Attn", "o-", "plot_sliced", RESULT_INDEX["fg_attn_tflops"]),
    ("FG-Attn+scheduler", "^-", "plot_sliced_sched", RESULT_INDEX["fg_attn_scheduler_tflops"]),
    ("sliced sorted", "v-", "plot_sliced_sorted", RESULT_INDEX["fg_attn_sorted_tflops"]),
    ("sliced sorted sched", "x-", "plot_sliced_sorted_sched", RESULT_INDEX["fg_attn_sorted_scheduler_tflops"]),
    ("flashinfer", "s-", "plot_flashinfer_random", RESULT_INDEX["flashinfer_tflops"]),
    ("flashinfer sorted", "D-", "plot_flashinfer_sorted", RESULT_INDEX["flashinfer_sorted_tflops"]),
)


def _parse_float_list(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x]


def _dtype(name: str) -> torch.dtype:
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16
    if name in ("fp16", "float16", "half"):
        return torch.float16
    raise ValueError(f"unsupported dtype: {name}")


def _make_skewed_blocks(
    *,
    B: int,
    H: int,
    n_q: int,
    n_k: int,
    density: float,
    skew: float,
    device: torch.device,
    order: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return keep mask plus per-row K-block lengths.

    density controls the mean number of K blocks per Q block. skew=0 gives a
    constant length. Larger skew creates a linear ramp around that mean.
    order=random permutes the ramp independently per (B,H); order=descending
    puts the longest rows at query block 0.
    """
    mean_blocks = max(1.0, density * n_k)
    q = torch.arange(n_q, device=device, dtype=torch.float32)
    norm = 2.0 * (q - (n_q - 1) / 2.0) / max(n_q - 1, 1)
    base = (mean_blocks * (1.0 + skew * norm)).round().clamp(1, n_k).to(torch.int32)

    lengths_flat = base.expand(B * H, -1).clone()
    if order == "descending":
        lengths_flat = lengths_flat.sort(dim=-1, descending=True).values
    elif order == "ascending":
        lengths_flat = lengths_flat.sort(dim=-1).values
    elif order == "random":
        for row in range(B * H):
            lengths_flat[row] = lengths_flat[row, torch.randperm(n_q, device=device)]
    else:
        raise ValueError(f"unknown order: {order}")
    lengths = lengths_flat.view(B, H, n_q).contiguous()

    max_kept = int(lengths.max().item())
    keep = torch.zeros(B, H, n_q, n_k, device=device, dtype=torch.uint8)
    pos = torch.arange(max_kept, device=device)[None, :]

    for b in range(B):
        for h in range(H):
            # Peak temporary is n_q x n_k per head. This is much smaller than
            # materializing B x H x n_q x n_k random scores.
            sample = torch.rand(n_q, n_k, device=device).argsort(dim=-1)[:, :max_kept]
            sample = sample.sort(dim=-1).values.to(torch.int64)
            row_lens = lengths[b, h].to(torch.int64)
            last_valid = sample.gather(1, (row_lens - 1).clamp_min(0).view(-1, 1))
            sample = torch.where(pos < row_lens[:, None], sample, last_valid)
            keep[b, h].scatter_(1, sample, 1)

    actual_lengths = keep.sum(dim=-1).to(torch.int32)
    torch.testing.assert_close(actual_lengths, lengths, rtol=0, atol=0)
    return keep, lengths


def _keep_to_flashinfer_indices(keep: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Build compact K-block indices for FlashInfer from the exact keep mask."""
    lengths = keep.sum(dim=-1).to(torch.int32)
    max_kept = max(int(lengths.max().item()), 1)
    B, H, n_q, n_k = keep.shape
    indices = torch.empty(B, H, n_q, max_kept, device=keep.device, dtype=torch.int64)
    arange_k = torch.arange(n_k, device=keep.device, dtype=torch.int64)
    pos = torch.arange(max_kept, device=keep.device)[None, :]

    for b in range(B):
        for h in range(H):
            row_idx = arange_k.expand(n_q, n_k).masked_fill(~keep[b, h].bool(), n_k).sort(dim=-1).values[:, :max_kept]
            row_lens = lengths[b, h].to(torch.int64)
            last_valid = row_idx.gather(1, (row_lens - 1).clamp_min(0).view(-1, 1))
            indices[b, h] = torch.where(pos < row_lens[:, None], row_idx, last_valid)
    assert int(indices.min().item()) >= 0
    assert int(indices.max().item()) < n_k
    return lengths, indices.contiguous()


def _sparse_tflops(ms: float, *, B: int, H: int, Sq: int, D: int, kv_blocks: torch.Tensor, kb: int) -> float:
    mean_kv_tokens = kv_blocks.float().mean().item() * kb
    flops = 4.0 * B * H * Sq * mean_kv_tokens * D
    return flops / (ms * 1e-3) / 1e12


def _make_fa3_kernel_args(
    keep: torch.Tensor,
    *,
    B: int,
    H: int,
    Sk: int,
    kb: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    kv_block_idx = keep_to_kv_indices(keep)
    kv_page_idx, kv_lengths = _kv_blocks_to_page_table(
        kv_block_idx, B=B, H=H, Sk=Sk, k_blocksz=kb, device=device
    )
    return kv_page_idx, kv_lengths


def _fmt_ms(ms: float) -> str:
    return f"{ms:9.3f}" if not math.isnan(ms) else f"{'--':>9}"


def _json_float(x: float) -> float | None:
    return None if math.isnan(x) else float(x)


def _flashinfer_fa3_index_tokens(kv_lengths: torch.Tensor, kb: int) -> int:
    # vectorsparse_init creates one FlashInfer wrapper per batch element, so the
    # relevant buffer pressure is the largest per-batch expanded index count.
    per_batch_blocks = kv_lengths.to(torch.int64).sum(dim=(1, 2))
    return int(per_batch_blocks.max().item()) * kb


def _time_flashinfer_run(
    plan,
    kv_lengths,
    kv_indices,
    *,
    warmup: int,
    rep: int,
    measure_plan: bool,
) -> tuple[float, float]:
    run = plan(kv_lengths, kv_indices)
    ms_run = do_bench(run, warmup=warmup, rep=rep)
    ms_plan = float("nan")
    if measure_plan:
        ms_plan = do_bench(lambda: plan(kv_lengths, kv_indices), warmup=warmup, rep=rep)
    return ms_plan, ms_run


def _dense_xformers_tflops(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, D: int, warmup: int, rep: int) -> float:
    import xformers.ops as xops

    ms = do_bench(lambda: xops.memory_efficient_attention(q, k, v, scale=D**-0.5), warmup=warmup, rep=rep)
    B, Sq, H, _ = q.shape
    Sk = k.shape[1]
    flops = 4.0 * B * H * Sq * Sk * D
    return flops / (ms * 1e-3) / 1e12


def run_skew_benchmark(args: argparse.Namespace) -> None:
    try:
        from vectorsparse import vectorsparse_init
    except ModuleNotFoundError as exc:
        if exc.name == "flashinfer":
            raise ModuleNotFoundError(
                "flashinfer is required for this benchmark. Activate the environment "
                "where flashinfer is installed before running compare_with_flashinfer.py."
            ) from exc
        raise

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    dtype = _dtype(args.dtype)

    B, H, Sq, Sk, D = args.batch, args.heads, args.seqlen_q, args.seqlen_k, args.head_dim
    qb, kb = args.q_block, args.k_block
    assert qb == 128, "sliced FA3 scheduler path assumes q_block=128"
    assert Sk % kb == 0, "FlashInfer col_block_size path requires seqlen_k divisible by k_block"

    n_q = triton.cdiv(Sq, qb)
    n_k = Sk // kb

    q_bhsd = torch.randn(B, H, Sq, D, device=device, dtype=dtype)
    k_bhsd = torch.randn(B, H, Sk, D, device=device, dtype=dtype)
    v_bhsd = torch.randn(B, H, Sk, D, device=device, dtype=dtype)
    q_bshd = q_bhsd.permute(0, 2, 1, 3).contiguous()
    k_bshd = k_bhsd.permute(0, 2, 1, 3).contiguous()
    v_bshd = v_bhsd.permute(0, 2, 1, 3).contiguous()
    q_fa3, k_pool, v_pool = _prepare_fa3_block_layouts(q_bhsd, k_bhsd, v_bhsd, Sk=Sk, k_blocksz=kb)
    sm_scale = 1.0 / math.sqrt(D)

    fi_plan = vectorsparse_init(q_bshd, k_bshd, v_bshd, block_size=qb, col_block_size=kb)
    dense_tflops = float("nan")
    if args.baseline:
        dense_tflops = _dense_xformers_tflops(q_bshd, k_bshd, v_bshd, D=D, warmup=args.warmup, rep=args.rep)

    dev_name = torch.cuda.get_device_name(device)
    print(f"\nFlashInfer vs sliced FA3 skew benchmark on {dev_name}")
    print(f"B={B} H={H} Sq={Sq} Sk={Sk} D={D} dtype={dtype} blocks={qb}x{kb}")
    print(f"n_q={n_q} n_k={n_k} warmup={args.warmup} rep={args.rep}\n")
    print("FA3 columns time only the sliced FA3 kernel; keep->indices/page-table/layout setup is precomputed.\n")
    print("FlashInfer FA3 rows are skipped when expanded sparse indices exceed its 128M-entry buffer.\n")
    if args.baseline:
        print(f"xFormers dense baseline: {dense_tflops:.1f} TFLOP/s\n")

    header = (
        f"{'skew':>5} {'dens':>6} {'eff':>6} {'min':>5} {'max':>5} "
        f"{'fa3-rnd':>9} {'rnd-sch':>9} {'fa3-sort':>9} {'sort-sch':>9} "
        f"{'fi-rnd':>9} {'fi-sort':>9} {'fi-plan':>9} {'fa3 TF':>8} {'fi TF':>8}"
    )
    print(header)
    print("-" * len(header))

    results = []
    for skew in args.skews:
        max_density = 1.0 / (1.0 + skew) if skew > 0 else 1.0
        for density in args.densities:
            if density > max_density:
                continue
            keep_r, len_r = _make_skewed_blocks(
                B=B, H=H, n_q=n_q, n_k=n_k, density=density, skew=skew, device=device, order="random"
            )
            keep_s, len_s = _make_skewed_blocks(
                B=B, H=H, n_q=n_q, n_k=n_k, density=density, skew=skew, device=device, order="descending"
            )
            len_fi_r, idx_r = _keep_to_flashinfer_indices(keep_r)
            len_fi_s, idx_s = _keep_to_flashinfer_indices(keep_s)

            page_r, kv_len_r = _make_fa3_kernel_args(
                keep_r, B=B, H=H, Sk=Sk, kb=kb, device=device
            )
            page_s, kv_len_s = _make_fa3_kernel_args(
                keep_s, B=B, H=H, Sk=Sk, kb=kb, device=device
            )
            order_r = kv_len_r.argsort(dim=-1, descending=True).to(torch.int32).contiguous()
            order_s = kv_len_s.argsort(dim=-1, descending=True).to(torch.int32).contiguous()

            ms_fa3 = do_bench(
                lambda: _fa3_paged_sliced_forward(
                    q_fa3, k_pool, v_pool, page_r, kv_len_r, sm_scale=sm_scale
                ),
                warmup=args.warmup,
                rep=args.rep,
            )
            ms_fa3_sched = do_bench(
                lambda: _fa3_paged_sliced_forward(
                    q_fa3, k_pool, v_pool, page_r, kv_len_r, order_r, sm_scale=sm_scale
                ),
                warmup=args.warmup,
                rep=args.rep,
            )
            ms_fa3_sort = do_bench(
                lambda: _fa3_paged_sliced_forward(
                    q_fa3, k_pool, v_pool, page_s, kv_len_s, sm_scale=sm_scale
                ),
                warmup=args.warmup,
                rep=args.rep,
            )
            ms_fa3_sort_sched = do_bench(
                lambda: _fa3_paged_sliced_forward(
                    q_fa3, k_pool, v_pool, page_s, kv_len_s, order_s, sm_scale=sm_scale
                ),
                warmup=args.warmup,
                rep=args.rep,
            )
            fi_index_tokens = max(
                _flashinfer_fa3_index_tokens(len_fi_r, kb),
                _flashinfer_fa3_index_tokens(len_fi_s, kb),
            )
            if fi_index_tokens >= 128 * 1024 * 1024:
                ms_fi_plan_r = ms_fi_r = ms_fi_s = float("nan")
            else:
                ms_fi_plan_r, ms_fi_r = _time_flashinfer_run(
                    fi_plan, len_fi_r, idx_r, warmup=args.warmup, rep=args.rep, measure_plan=args.measure_plan
                )
                _, ms_fi_s = _time_flashinfer_run(
                    fi_plan, len_fi_s, idx_s, warmup=args.warmup, rep=args.rep, measure_plan=False
                )

            eff_density = len_r.float().mean().item() / n_k
            fa3_tf = _sparse_tflops(ms_fa3_sched, B=B, H=H, Sq=Sq, D=D, kv_blocks=len_r, kb=kb)
            fi_tf = _sparse_tflops(ms_fi_r, B=B, H=H, Sq=Sq, D=D, kv_blocks=len_r, kb=kb) if not math.isnan(ms_fi_r) else float("nan")
            results.append(
                (
                    skew,
                    density,
                    eff_density,
                    _sparse_tflops(ms_fa3, B=B, H=H, Sq=Sq, D=D, kv_blocks=len_r, kb=kb),
                    fa3_tf,
                    _sparse_tflops(ms_fa3_sort, B=B, H=H, Sq=Sq, D=D, kv_blocks=len_s, kb=kb),
                    _sparse_tflops(ms_fa3_sort_sched, B=B, H=H, Sq=Sq, D=D, kv_blocks=len_s, kb=kb),
                    fi_tf,
                    _sparse_tflops(ms_fi_s, B=B, H=H, Sq=Sq, D=D, kv_blocks=len_s, kb=kb) if not math.isnan(ms_fi_s) else float("nan"),
                )
            )

            print(
                f"{skew:5.2f} {density:6.3f} {eff_density:6.3f} "
                f"{int(len_r.min().item()):5d} {int(len_r.max().item()):5d} "
                f"{ms_fa3:9.3f} {ms_fa3_sched:9.3f} {ms_fa3_sort:9.3f} {ms_fa3_sort_sched:9.3f} "
                f"{_fmt_ms(ms_fi_r)} {_fmt_ms(ms_fi_s)} {_fmt_ms(ms_fi_plan_r)} {fa3_tf:8.1f} {_fmt_ms(fi_tf)}"
            )

    if args.plot:
        _plot_results(results, args.output, args, dense_tflops)
    if args.json:
        _write_json_results(results, args.json, args, dense_tflops)


def _plot_results(results, output: str, args: argparse.Namespace, dense_tflops: float) -> None:
    import matplotlib.pyplot as plt

    enabled = [(label, fmt, idx) for label, fmt, attr, idx in PLOT_SERIES if getattr(args, attr)]
    if not enabled:
        raise ValueError("at least one plot series must be enabled")

    skews = sorted({r[0] for r in results})
    fig, axes = plt.subplots(1, len(skews), figsize=(5 * len(skews), 4), sharey=True)
    if len(skews) == 1:
        axes = [axes]
    for ax, skew in zip(axes, skews):
        rows = [r for r in results if r[0] == skew]
        densities = [100.0 * r[1] for r in rows]
        for label, fmt, idx in enabled:
            ax.plot(densities, [r[idx] for r in rows], fmt, label=label)
        if args.baseline and not math.isnan(dense_tflops):
            ax.axhline(dense_tflops, linestyle="--", color="black", linewidth=1.0, label="Dense FA3")
        ax.set_title(f"skew={skew:.2f}")
        ax.set_xlabel("density (%)")
        ax.set_ylabel("TFLOP/s")
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output)
    print(f"\nPlot saved to {output}")


def _write_json_results(results, output: str, args: argparse.Namespace, dense_tflops: float) -> None:
    payload = {
        "config": {
            "batch": args.batch,
            "heads": args.heads,
            "seqlen_q": args.seqlen_q,
            "seqlen_k": args.seqlen_k,
            "head_dim": args.head_dim,
            "q_block": args.q_block,
            "k_block": args.k_block,
            "dtype": args.dtype,
            "densities": args.densities,
            "skews": args.skews,
            "warmup": args.warmup,
            "rep": args.rep,
            "seed": args.seed,
        },
        "baseline": {
            "name": "xFormers dense",
            "tflops": _json_float(dense_tflops),
        },
        "series": [dict(zip(RESULT_KEYS, (_json_float(x) for x in row))) for row in results],
    }
    with open(output, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"JSON saved to {output}")


def _read_json_results(path: str) -> tuple[list[tuple[float, ...]], float]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    results = []
    for row in payload["series"]:
        values = []
        for key in RESULT_KEYS:
            value = row.get(key)
            values.append(float("nan") if value is None else float(value))
        results.append(tuple(values))

    baseline = payload.get("baseline", {}).get("tflops")
    dense_tflops = float("nan") if baseline is None else float(baseline)
    return results, dense_tflops


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FlashInfer and sliced FA3 across length skew.")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--heads", type=int, default=12)
    parser.add_argument("--seqlen-q", type=int, default=32768)
    parser.add_argument("--seqlen-k", type=int, default=32768)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--q-block", type=int, default=128)
    parser.add_argument("--k-block", type=int, default=64)
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--densities", type=_parse_float_list, default=[0.10, 0.20, 0.30, 0.40, 0.50])
    parser.add_argument("--skews", type=_parse_float_list, default=[0.00, 0.20, 0.40, 0.60])
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rep", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--measure-plan", action="store_true")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--plot-json", metavar="PATH", help="plot from an existing JSON file and skip benchmarking")
    parser.add_argument("--baseline", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output", default="flashinfer_sliced_skew.pdf")
    parser.add_argument("--json", default="flashinfer_sliced_skew.json")
    parser.add_argument("--plot-sliced", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--plot-sliced-sched", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--plot-sliced-sorted", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--plot-sliced-sorted-sched", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--plot-flashinfer-random", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--plot-flashinfer-sorted", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()
    if args.plot_json:
        results, dense_tflops = _read_json_results(args.plot_json)
        _plot_results(results, args.output, args, dense_tflops)
        return
    run_skew_benchmark(args)


if __name__ == "__main__":
    main()
