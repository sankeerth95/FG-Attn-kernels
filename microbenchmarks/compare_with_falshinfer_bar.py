import argparse
import json
import math
import os
import sys

import torch
import triton
from triton.testing import do_bench

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from blocksparse_attn_fa3 import (
    _fa3_paged_sliced_forward,
    _kv_blocks_to_page_table,
    _prepare_fa3_block_layouts,
)
from triton_blocksparse import keep_to_kv_indices


METHODS = (
    ("baseline", "FA3"),
    ("flashinfer", "flashinfer"),
    ("fg_consecutive", "FG-Attn+merge-consecutive"),
    ("fg_xor", "FG-Attn+merge-XOR"),
)

DEFAULT_PLOT_CONFIG = {
    "bar_width": 0.24,
    "figure_width": 14.0,
    "figure_height": 3.6,
    "legend_fontsize": 8,
    "xlabel_fontsize": 10,
    "ylabel_fontsize": 11,
    "ytick_fontsize": 9,
    "speedup_fontsize": 8,
    "speedup_y_pad": 0.03,
    "total_speedup_y": 0.03,
    "legend_ncol": 2,
    "y_limit": 1.5,
    "x_margin": 0.01,
    "x_step": 0.68,
}


def _parse_int_list(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x]


def _parse_float_list(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x]


def _dtype(name: str) -> torch.dtype:
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16
    if name in ("fp16", "float16", "half"):
        return torch.float16
    raise ValueError(f"unsupported dtype: {name}")


def _json_float(x: float) -> float | None:
    return None if math.isnan(x) else float(x)


def _fmt_ms(ms: float) -> str:
    return f"{ms:9.3f}" if not math.isnan(ms) else f"{'--':>9}"


def _fmt_ratio(x: float) -> str:
    return f"{x:9.3f}" if not math.isnan(x) else f"{'--':>9}"


def _norm(value: float, baseline: float) -> float:
    if math.isnan(value) or math.isnan(baseline) or baseline == 0:
        return float("nan")
    return value / baseline


def _load_plot_config(path: str | None) -> dict:
    cfg = dict(DEFAULT_PLOT_CONFIG)
    if path is None:
        default_path = os.path.join(os.path.dirname(__file__), "flashinfer_bar_plot_config.json")
        if os.path.exists(default_path):
            path = default_path
    if path:
        with open(path, "r", encoding="utf-8") as f:
            cfg.update(json.load(f))
    return cfg


def _density_output_path(output: str, density: float) -> str:
    root, ext = os.path.splitext(output)
    if not ext:
        ext = ".pdf"
    return f"{root}_{int(round(density * 100))}pct{ext}"


def _make_keep(B: int, H: int, n_q: int, n_k: int, density: float, device: torch.device) -> torch.Tensor:
    keep = (torch.rand(B, H, n_q, n_k, device=device) < density).to(torch.uint8)
    keep[:, :, :, 0] = 1
    return keep


def _keep_merge_to_128(keep: torch.Tensor, q_blocksz: int, Sq: int) -> torch.Tensor:
    if q_blocksz == 128:
        return keep
    B, H, n_q, n_k = keep.shape
    cluster_size = 128 // q_blocksz
    n_q_128 = triton.cdiv(Sq, 128)
    keep_bool = keep.bool()
    pad = n_q_128 * cluster_size - n_q
    if pad > 0:
        keep_bool = torch.cat([keep_bool, keep_bool.new_zeros(B, H, pad, n_k)], dim=2)
    return keep_bool.reshape(B, H, n_q_128, cluster_size, n_k).any(dim=3).to(keep.dtype)


def _keep_to_flashinfer_indices(keep: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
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
    return lengths, indices.contiguous()


def _flashinfer_fa3_index_tokens(kv_lengths: torch.Tensor, kb: int) -> int:
    per_batch_blocks = kv_lengths.to(torch.int64).sum(dim=(1, 2))
    return int(per_batch_blocks.max().item()) * kb


def _fa3_kernel_from_keep(
    q_fa3: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    keep_128: torch.Tensor,
    *,
    B: int,
    H: int,
    Sk: int,
    kb: int,
    D: int,
    warmup: int,
    rep: int,
) -> tuple[float, float, float]:
    kv_block_idx = keep_to_kv_indices(keep_128)
    kv_page_idx, kv_lengths = _kv_blocks_to_page_table(kv_block_idx, B=B, H=H, Sk=Sk, k_blocksz=kb, device=keep_128.device)

    idx_ms = do_bench(lambda: keep_to_kv_indices(keep_128), warmup=warmup, rep=rep)
    page_ms = do_bench(
        lambda: _kv_blocks_to_page_table(kv_block_idx, B=B, H=H, Sk=Sk, k_blocksz=kb, device=keep_128.device),
        warmup=warmup,
        rep=rep,
    )
    kernel_ms = do_bench(
        lambda: _fa3_paged_sliced_forward(
            q_fa3, k_pool, v_pool, kv_page_idx, kv_lengths, sm_scale=1.0 / math.sqrt(D)
        ),
        warmup=warmup,
        rep=rep,
    )
    return float(kernel_ms), float(idx_ms), float(page_ms)


def _baseline_xformers_ms(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, D: int, warmup: int, rep: int) -> float:
    import xformers.ops as xops

    return float(do_bench(lambda: xops.memory_efficient_attention(q, k, v, scale=D**-0.5), warmup=warmup, rep=rep))


def _flashinfer_plan_and_run(fi_plan, keep_128: torch.Tensor, *, kb: int, warmup: int, rep: int) -> tuple[float, float]:
    kv_lengths, kv_indices = _keep_to_flashinfer_indices(keep_128)
    if _flashinfer_fa3_index_tokens(kv_lengths, kb) >= 128 * 1024 * 1024:
        return float("nan"), float("nan")
    run = fi_plan(kv_lengths, kv_indices)
    kernel_ms = do_bench(run, warmup=warmup, rep=rep)
    plan_ms = do_bench(lambda: fi_plan(kv_lengths, kv_indices), warmup=warmup, rep=rep)
    return float(kernel_ms), float(plan_ms)


def _load_xor_helpers():
    from fgblocksparse_attn_fa3 import _apply_fg_order, _gather_fg_blocks, compute_fg_order

    return compute_fg_order, _apply_fg_order, _gather_fg_blocks


def _bench_consecutive(
    q_fa3: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    keep_fg: torch.Tensor,
    *,
    B: int,
    H: int,
    Sq: int,
    Sk: int,
    D: int,
    qb: int,
    kb: int,
    warmup: int,
    rep: int,
) -> tuple[float, float, torch.Tensor]:
    if qb == 128:
        keep_128 = keep_fg
        merge_ms = 0.0
    else:
        keep_128 = _keep_merge_to_128(keep_fg, qb, Sq)
        merge_ms = do_bench(lambda: _keep_merge_to_128(keep_fg, qb, Sq), warmup=warmup, rep=rep)
    kernel_ms, idx_ms, page_ms = _fa3_kernel_from_keep(
        q_fa3, k_pool, v_pool, keep_128, B=B, H=H, Sk=Sk, kb=kb, D=D, warmup=warmup, rep=rep
    )
    return kernel_ms, float(merge_ms + idx_ms + page_ms), keep_128


def _bench_xor(
    q_bhsd: torch.Tensor,
    k_bhsd: torch.Tensor,
    v_bhsd: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    keep_fg: torch.Tensor,
    *,
    B: int,
    H: int,
    Sq: int,
    Sk: int,
    D: int,
    qb: int,
    kb: int,
    warmup: int,
    rep: int,
    xor_order_rep: int,
) -> tuple[float, float]:
    if qb == 128:
        q_fa3 = q_bhsd.permute(0, 2, 1, 3)
        keep_128 = keep_fg
        merge_ms = 0.0
    else:
        compute_fg_order, _apply_fg_order, _gather_fg_blocks = _load_xor_helpers()
        cs = 128 // qb
        order_ms = do_bench(lambda: compute_fg_order(keep_fg, cs, Sq), warmup=1, rep=xor_order_rep)
        order, _ = compute_fg_order(keep_fg, cs, Sq)
        keep_128 = _apply_fg_order(keep_fg, order, cs)
        merge_ms = float(order_ms)
        merge_ms += float(do_bench(lambda: _apply_fg_order(keep_fg, order, cs), warmup=warmup, rep=rep))
        q_reordered = _gather_fg_blocks(q_bhsd, order, qb)
        merge_ms += float(do_bench(lambda: _gather_fg_blocks(q_bhsd, order, qb), warmup=warmup, rep=rep))
        q_fa3 = q_reordered.permute(0, 2, 1, 3)

    kernel_ms, idx_ms, page_ms = _fa3_kernel_from_keep(
        q_fa3, k_pool, v_pool, keep_128, B=B, H=H, Sk=Sk, kb=kb, D=D, warmup=warmup, rep=rep
    )
    return kernel_ms, float(merge_ms + idx_ms + page_ms)


def _row_template(qb: int, kb: int, density: float) -> dict[str, float]:
    row = {"q_block": float(qb), "k_block": float(kb), "density": float(density)}
    for method, _ in METHODS:
        row[f"{method}_kernel_ms"] = float("nan")
        row[f"{method}_plan_ms"] = float("nan")
    return row


def _print_table(results: list[dict[str, float]]) -> None:
    print(
        f"{'qb':>5} {'kb':>5} {'dens':>6} "
        f"{'base':>9} "
        f"{'fi ker':>9} {'fi plan':>9} "
        f"{'con ker':>9} {'con plan':>9} "
        f"{'xor ker':>9} {'xor plan':>9}"
    )
    print("-" * 92)
    for r in _ordered_results(results):
        base = r["baseline_kernel_ms"]
        print(
            f"{int(r['q_block']):5d} {int(r['k_block']):5d} {r['density']:6.2f} "
            f"{_fmt_ratio(1.0)} "
            f"{_fmt_ratio(_norm(r['flashinfer_kernel_ms'], base))} {_fmt_ratio(_norm(r['flashinfer_plan_ms'], base))} "
            f"{_fmt_ratio(_norm(r['fg_consecutive_kernel_ms'], base))} {_fmt_ratio(_norm(r['fg_consecutive_plan_ms'], base))} "
            f"{_fmt_ratio(_norm(r['fg_xor_kernel_ms'], base))} {_fmt_ratio(_norm(r['fg_xor_plan_ms'], base))}"
        )


def _ordered_results(results: list[dict[str, float]]) -> list[dict[str, float]]:
    return sorted(results, key=lambda r: (-int(r["q_block"]), -int(r["k_block"]), r["density"]))


def run_benchmark(args: argparse.Namespace) -> None:
    try:
        from vectorsparse import blocksparse_init, vectorsparse_init
    except ModuleNotFoundError as exc:
        if exc.name == "flashinfer":
            raise ModuleNotFoundError("flashinfer is required for this benchmark") from exc
        raise

    _fi_init = blocksparse_init if args.wrapper == "blocksparse" else vectorsparse_init

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    dtype = _dtype(args.dtype)
    B, H, Sq, Sk, D = args.batch, args.heads, args.seqlen_q, args.seqlen_k, args.head_dim

    q_bhsd = torch.randn(B, H, Sq, D, device=device, dtype=dtype)
    k_bhsd = torch.randn(B, H, Sk, D, device=device, dtype=dtype)
    v_bhsd = torch.randn(B, H, Sk, D, device=device, dtype=dtype)
    q_bshd = q_bhsd.permute(0, 2, 1, 3).contiguous()
    k_bshd = k_bhsd.permute(0, 2, 1, 3).contiguous()
    v_bshd = v_bhsd.permute(0, 2, 1, 3).contiguous()
    baseline_ms = _baseline_xformers_ms(q_bshd, k_bshd, v_bshd, D=D, warmup=args.warmup, rep=args.rep)

    print(f"\nLatency stacked-bar data on {torch.cuda.get_device_name(device)}")
    print(f"B={B} H={H} Sq={Sq} Sk={Sk} D={D} dtype={dtype} warmup={args.warmup} rep={args.rep}\n")

    results = []
    for qb in args.q_blocks:
        assert 128 % qb == 0, "q_block must divide 128 for FG merge"
        for kb in args.k_blocks:
            assert Sk % kb == 0, "FlashInfer requires seqlen_k divisible by k_block"
            n_q_fg = triton.cdiv(Sq, qb)
            n_k = Sk // kb
            q_fa3, k_pool, v_pool = _prepare_fa3_block_layouts(q_bhsd, k_bhsd, v_bhsd, Sk=Sk, k_blocksz=kb)
            fi_plan = _fi_init(q_bshd, k_bshd, v_bshd, block_size=128, col_block_size=kb)

            for density in args.densities:
                keep_fg = _make_keep(B, H, n_q_fg, n_k, density, device)
                row = _row_template(qb, kb, density)
                row["baseline_kernel_ms"] = baseline_ms
                row["baseline_plan_ms"] = 0.0

                con_kernel, con_plan, keep_128 = _bench_consecutive(
                    q_fa3, k_pool, v_pool, keep_fg,
                    B=B, H=H, Sq=Sq, Sk=Sk, D=D, qb=qb, kb=kb, warmup=args.warmup, rep=args.rep,
                )
                row["fg_consecutive_kernel_ms"] = con_kernel
                row["fg_consecutive_plan_ms"] = con_plan

                xor_kernel, xor_plan = _bench_xor(
                    q_bhsd, k_bhsd, v_bhsd, k_pool, v_pool, keep_fg,
                    B=B, H=H, Sq=Sq, Sk=Sk, D=D, qb=qb, kb=kb,
                    warmup=args.warmup, rep=args.rep, xor_order_rep=args.xor_order_rep,
                )
                row["fg_xor_kernel_ms"] = xor_kernel
                row["fg_xor_plan_ms"] = xor_plan

                fi_kernel, fi_plan_ms = _flashinfer_plan_and_run(fi_plan, keep_128, kb=kb, warmup=args.warmup, rep=args.rep)
                row["flashinfer_kernel_ms"] = fi_kernel
                row["flashinfer_plan_ms"] = fi_plan_ms
                results.append(row)

    _print_table(results)
    if args.json:
        _write_json(results, args)
    if args.plot:
        _plot(results, args.output, args.plot_config)


def _write_json(results: list[dict[str, float]], args: argparse.Namespace) -> None:
    payload = {
        "config": {
            "batch": args.batch,
            "heads": args.heads,
            "seqlen_q": args.seqlen_q,
            "seqlen_k": args.seqlen_k,
            "head_dim": args.head_dim,
            "q_blocks": args.q_blocks,
            "k_blocks": args.k_blocks,
            "densities": args.densities,
            "dtype": args.dtype,
            "warmup": args.warmup,
            "rep": args.rep,
            "xor_order_rep": args.xor_order_rep,
            "seed": args.seed,
        },
        "methods": [{"key": key, "label": label} for key, label in METHODS],
        "series": [{k: _json_float(v) for k, v in row.items()} for row in results],
    }
    with open(args.json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nJSON saved to {args.json}")


def _read_json(path: str) -> list[dict[str, float]]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return [
        {k: (float("nan") if v is None else float(v)) for k, v in row.items()}
        for row in payload["series"]
    ]


def _plot(results: list[dict[str, float]], output: str, config_path: str | None = None) -> None:
    import matplotlib.pyplot as plt

    results = [r for r in results if int(r["k_block"]) != 8]
    cfg = _load_plot_config(config_path)
    densities = sorted({r["density"] for r in results})
    width = float(cfg["bar_width"])
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
    colors = ("#8c8c8c", "#f59e0b", "#3b82f6", "#10b981")

    clusters_by_density = {}
    for density in densities:
        clusters = []
        for r in _ordered_results([row for row in results if row["density"] == density]):
            cluster = (int(r["q_block"]), int(r["k_block"]))
            if cluster not in clusters:
                clusters.append(cluster)
        clusters_by_density[density] = clusters

    saved = []
    for density in densities:
        clusters = clusters_by_density[density]
        x = [i * float(cfg["x_step"]) for i in range(len(clusters))]
        fig, ax = plt.subplots(1, 1, figsize=(float(cfg["figure_width"]), float(cfg["figure_height"])))
        for offset, color, (method, label) in zip(offsets, colors, METHODS):
            baseline = [
                next((r["baseline_kernel_ms"] for r in results if (int(r["q_block"]), int(r["k_block"]), r["density"]) == (qb, kb, density)), float("nan"))
                for qb, kb in clusters
            ]
            kernel = [
                _norm(
                    next((r[f"{method}_kernel_ms"] for r in results if (int(r["q_block"]), int(r["k_block"]), r["density"]) == (qb, kb, density)), float("nan")),
                    base,
                )
                for (qb, kb), base in zip(clusters, baseline)
            ]
            plan = [
                _norm(
                    next((r[f"{method}_plan_ms"] for r in results if (int(r["q_block"]), int(r["k_block"]), r["density"]) == (qb, kb, density)), float("nan")),
                    base,
                )
                for (qb, kb), base in zip(clusters, baseline)
            ]
            xpos = [xi + offset for xi in x]
            totals = [
                (k + p) if not math.isnan(k) and not math.isnan(p) else float("nan")
                for k, p in zip(kernel, plan)
            ]
            ax.bar(xpos, kernel, width=width, label=f"{label} attn.", color=color, edgecolor="black", linewidth=0.8)
            ax.bar(
                xpos,
                plan,
                bottom=kernel,
                width=width,
                label=f"{label} planning",
                color=color,
                alpha=0.35,
                edgecolor="black",
                linewidth=0.8,
            )
            for x_pos, kernel_value, total_value in zip(xpos, kernel, totals):
                if method == "baseline" or math.isnan(kernel_value) or kernel_value <= 0:
                    continue
                ax.text(
                    x_pos,
                    float(cfg["total_speedup_y"]),
                    f"{1.0 / kernel_value:.2f}x",
                    ha="center",
                    va="bottom",
                    rotation=90,
                    fontsize=float(cfg["speedup_fontsize"]),
                    fontweight="bold",
                )
                if not math.isnan(total_value) and total_value > 0:
                    ax.text(
                        x_pos,
                        kernel_value + float(cfg["speedup_y_pad"]),
                        f"{1.0 / total_value:.2f}x",
                        ha="center",
                        va="bottom",
                        rotation=90,
                        fontsize=float(cfg["speedup_fontsize"]),
                        fontweight="bold",
                        color="red",
                    )

        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{qb}x{kb}" for qb, kb in clusters],
            rotation=0,
            ha="center",
            fontsize=float(cfg["xlabel_fontsize"]),
            fontweight="bold",
        )
        if cfg.get("y_limit") is None:
            ax.set_ylim(bottom=0)
        else:
            ax.set_ylim(0, float(cfg["y_limit"]))
        ax.margins(x=float(cfg["x_margin"]))
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_ylabel("Latency normalized to FA3", fontsize=float(cfg["ylabel_fontsize"]), fontweight="bold")
        ax.tick_params(axis="y", labelsize=float(cfg["ytick_fontsize"]))
        for tick in ax.get_yticklabels():
            tick.set_fontweight("bold")
        ax.legend(fontsize=float(cfg["legend_fontsize"]), ncol=int(cfg["legend_ncol"]))
        plt.tight_layout()
        path = _density_output_path(output, density)
        plt.savefig(path)
        plt.close(fig)
        saved.append(path)
    print("Plots saved to " + ", ".join(saved))


def main() -> None:
    parser = argparse.ArgumentParser(description="Stacked latency bar benchmark for FG-Attn and FlashInfer.")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--heads", type=int, default=12)
    parser.add_argument("--seqlen-q", type=int, default=32768)
    parser.add_argument("--seqlen-k", type=int, default=32768)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--q-blocks", type=_parse_int_list, default=[128, 64, 32])
    parser.add_argument("--k-blocks", type=_parse_int_list, default=[8, 16, 32, 64])
    parser.add_argument("--densities", type=_parse_float_list, default=[0.30, 0.50])
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rep", type=int, default=100)
    parser.add_argument("--xor-order-rep", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", default="flashinfer_bar.json")
    parser.add_argument("--from-json", help="read an existing JSON file and print the table without benchmarking")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--plot-json", help="read an existing JSON file and plot without benchmarking")
    parser.add_argument("--output", default="flashinfer_bar.pdf")
    parser.add_argument("--plot-config", help="JSON file overriding plot style config")
    parser.add_argument(
        "--wrapper",
        choices=["blocksparse", "variableblocksparse"],
        default="blocksparse",
        help="FlashInfer wrapper to use (default: blocksparse)",
    )
    args = parser.parse_args()

    if args.from_json:
        _print_table(_read_json(args.from_json))
        return
    if args.plot_json:
        _plot(_read_json(args.plot_json), args.output, args.plot_config)
        return
    run_benchmark(args)


if __name__ == "__main__":
    main()
