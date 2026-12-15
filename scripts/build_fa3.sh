#!/bin/bash
# Build the sliced-attention FA3 extension (flash-attention/hopper) into the active venv.
#   bash scripts/build_fa3.sh
# Needs nvcc (CUDA >= 12.3; the paper build used 12.6) but no GPU. MAX_JOBS sets compile parallelism.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

export MAX_JOBS="${MAX_JOBS:-8}"
export NVCC_THREADS="${NVCC_THREADS:-2}"

nvidia-smi --query-gpu=name,driver_version --format=csv || echo "no GPU visible (compile only)"
nvcc --version | tail -2
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"

cd "$FGATTN_KERNELS/flash-attention/hopper"
# always build from scratch: remove the old extension so a failed build can't leave a stale one
SO=flash_attn_3/_C.abi3.so
rm -f "$SO"
touch "$TMPDIR/fa3_build_start.$$"
# --no-deps: runtime deps come from `uv sync`
uv pip install --no-cache --no-build-isolation --no-deps --reinstall-package flash-attn-3 -e . 2>&1

# verify a fresh .so was produced and loads
[ "$SO" -nt "$TMPDIR/fa3_build_start.$$" ] || { echo "ERROR: $SO was not rebuilt"; exit 1; }
rm -f "$TMPDIR/fa3_build_start.$$"
ls -la --time-style=long-iso "$SO"
sha256sum "$SO"
python -c "import flash_attn_interface, flash_attn_3._C as C; print('FA3 OK:', C.__file__)"
