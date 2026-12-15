#!/bin/bash
# Compile the FlashInfer JIT module + xordist extension ahead of GPU runs (no GPU needed).
#   bash scripts/prebuild_jit.sh

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

export MAX_JOBS="${MAX_JOBS:-8}"
python "$FGATTN_KERNELS/scripts/prebuild_jit.py"
