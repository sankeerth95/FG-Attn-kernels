#!/bin/bash
# Reproduce the FA3 / FlashInfer / FG-Attn stacked latency bars
# (microbenchmarks/reference/flashinfer_bar_30pct.pdf and flashinfer_bar_50pct.pdf) on one H100.
#   bash scripts/run_flashinfer_bar.sh

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

OUT="${OUT:-$FGATTN_KERNELS/results/microbench/flashinfer_bar_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT"

nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv

cd "$FGATTN_KERNELS/microbenchmarks"
# defaults match the paper run: B=1 H=12 S=32768 D=128 bf16, q_blocks 128,64,32,
# k_blocks 8,16,32,64, densities 0.3,0.5, warmup 20, rep 100, seed 0.
# The paper figures used FlashInfer's per-head VariableBlockSparseAttentionWrapper
# (vectorsparse_init); the script's default 'blocksparse' wrapper shares one mask
# across heads and fails in plan() for H>1.
python compare_with_falshinfer_bar.py \
    --wrapper variableblocksparse \
    --json "$OUT/flashinfer_bar.json" \
    --plot --output "$OUT/flashinfer_bar.pdf"

python "$FGATTN_KERNELS/scripts/compare_bar_json.py" \
    "$FGATTN_KERNELS/microbenchmarks/reference/flashinfer_bar.json" \
    "$OUT/flashinfer_bar.json"
