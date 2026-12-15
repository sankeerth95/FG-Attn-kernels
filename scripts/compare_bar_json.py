"""Compare compare_with_falshinfer_bar.py JSON outputs against a reference.

Reports, per (q_block x k_block, density), the speedups over FA3 that the bar
plots annotate: kernel-only (black labels) and kernel+planning (red labels).

usage: python compare_bar_json.py REF.json NEW.json [NEW2.json ...]
  one NEW  -> ref -> new (relative diff)
  several  -> ref | mean of runs [min-max] (mean relative diff)
"""
import json
import math
import statistics
import sys

METHODS = (("flashinfer", "FI"), ("fg_consecutive", "con"), ("fg_xor", "xor"))


def load(path):
    with open(path) as f:
        payload = json.load(f)
    rows = {}
    for r in payload["series"]:
        key = (int(r["q_block"]), int(r["k_block"]), float(r["density"]))
        rows[key] = {k: (float("nan") if v is None else float(v)) for k, v in r.items()}
    return rows


def speedups(r):
    base = r["baseline_kernel_ms"]
    out = {}
    for m, _ in METHODS:
        k, p = r[f"{m}_kernel_ms"], r[f"{m}_plan_ms"]
        out[m] = (base / k, base / (k + p))
    return out


def main():
    ref, runs = load(sys.argv[1]), [load(p) for p in sys.argv[2:]]
    keys = sorted(set(ref).intersection(*runs), key=lambda k: (k[2], -k[0], -k[1]))
    multi = len(runs) > 1
    hdr = "  ".join(f"{lbl + ' ker':>23} {lbl + ' tot':>23}" if multi else f"{lbl + ' ker':>17} {lbl + ' tot':>17}" for _, lbl in METHODS)
    title = f"ref | mean of {len(runs)} runs [min-max] (mean rel. diff)" if multi else "ref -> new (rel. diff)"
    print(f"\nspeedup over FA3: {title}\n{'cfg':>12} {'dens':>5}  {'FA3 ms':>15}  {hdr}")
    worst, outside, total = 0.0, 0, 0
    for key in keys:
        qb, kb, d = key
        rs = speedups(ref[key])
        ns = [speedups(run[key]) for run in runs]
        cells = []
        for m, _ in METHODS:
            for i in range(2):
                a = rs[m][i]
                vals = [s[m][i] for s in ns]
                mean = statistics.fmean(vals)
                rel = (mean - a) / a if not (math.isnan(a) or math.isnan(mean)) else float("nan")
                if kb != 8 and not math.isnan(rel):  # k_block 8 is not plotted
                    worst = max(worst, abs(rel))
                    total += 1
                    outside += not (min(vals) - 0.005 <= a <= max(vals) + 0.005)
                if multi:
                    cells.append(f"{a:4.2f}|{mean:4.2f}[{min(vals):4.2f}-{max(vals):4.2f}]({rel:+3.0%})")
                else:
                    cells.append(f"{a:5.2f}->{mean:5.2f}({rel:+5.0%})")
        fa3 = [run[key]["baseline_kernel_ms"] for run in runs]
        fa3s = f"{ref[key]['baseline_kernel_ms']:6.3f}->{statistics.fmean(fa3):6.3f}"
        print(f"{qb:>5}x{kb:<6} {d:5.2f}  {fa3s:>15}  " + "  ".join(cells))
    print(f"\nmax |rel diff| of {'mean ' if multi else ''}over plotted configs: {worst:.1%}")
    if multi:
        print(f"reference label inside the [min-max] of the runs: {total - outside}/{total}")


if __name__ == "__main__":
    main()
