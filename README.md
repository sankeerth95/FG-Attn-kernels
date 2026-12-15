# FG-Attn kernels

Kernels and microbenchmarks for **FG-Attn: Leveraging Fine-Grained Sparse Attention in Video Diffusion Models**.
The end-to-end video generation code lives in [FG-Attn](https://github.com/sankeerth95/FG-Attn).

| path | contents |
|---|---|
| `flash-attention/` | submodule: FlashAttention 3 (`hopper/`) with sliced attention, branch [`fg-attn`](https://github.com/sankeerth95/flashattention_fork/tree/fg-attn) of a fork of [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) |
| `microbenchmarks/` | FG-Attn Python wrappers, correctness tests and the kernel benchmarks |
| `microbenchmarks/reference/` | outputs behind the paper's microbenchmark figures |
| `microbenchmarks/reproduced/` | reruns of the latency-bar benchmark from this repo |
| `xordist/` | XOR-distance mask merging (`mask_merge.py`, `nn_chain.cpp`) and its density analyses |
| `scripts/` | environment, build, run and comparison scripts |

## Requirements

- NVIDIA H100 (sm90) for running; building needs only the CUDA toolkit
- CUDA toolkit >= 12.3 with `nvcc` on `PATH` (the paper build used 12.6)
- [uv](https://docs.astral.sh/uv/), Python 3.13

## Setup

```bash
git clone --recursive https://github.com/sankeerth95/FG-Attn-kernels.git
cd FG-Attn-kernels
uv sync                       # creates .venv with the pinned versions from uv.lock
bash scripts/build_fa3.sh     # builds flash-attention/hopper into .venv (no GPU needed)
bash scripts/prebuild_jit.sh  # optional: compiles FlashInfer and xordist JIT modules ahead of time
```

Machine-specific settings (scratch directory, CUDA location, a venv elsewhere) go in
`local/site.env`, which is git-ignored; see `site.env.example`.

## Reproducing the latency bars

```bash
bash scripts/run_flashinfer_bar.sh
```

This runs FA3 (dense), FlashInfer and FG-Attn (consecutive and XOR merge) at
B=1, H=12, S=32768, D=128, bf16, for q blocks 128/64/32, k blocks 8–64 and densities 0.3/0.5.
It writes `flashinfer_bar.json` and `flashinfer_bar_{30,50}pct.pdf` under `results/microbench/`,
then prints each speedup over FA3 next to the reference in `microbenchmarks/reference/`.

To compare several runs at once:

```bash
python scripts/compare_bar_json.py microbenchmarks/reference/flashinfer_bar.json results/microbench/*/flashinfer_bar.json
```

`microbenchmarks/reproduced/h100_2026-10-02/` holds three such runs on an H100 80GB HBM3,
with the kernel at flash-attention commit `9d52eaf` (the later commits on `fg-attn` only add opt-in modes).
The mean speedups are within 7.7% of the reference (`compare_3runs.txt`).
FA3 itself ran about 5% slower there than in the reference run (9.78 ms vs 9.33 ms), which shifts the speedups up by a similar amount.

## Tests

```bash
source scripts/env.sh
cd microbenchmarks
python test_sliced_correctness.py
python test_sliced_gather.py
python test_sliced_mask.py
```

## License

MIT (see `LICENSE`), except the `flash-attention` submodule, which keeps FlashAttention's BSD 3-Clause license.
