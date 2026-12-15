#!/bin/bash
# Source this before building or running anything:
#   source scripts/env.sh
# Machine-specific setup (CUDA toolkit, scratch dirs, a venv elsewhere) goes in
# local/site.env, which is git-ignored and sourced first if present; see site.env.example.

FGATTN_KERNELS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export FGATTN_KERNELS

[ -f "$FGATTN_KERNELS/local/site.env" ] && source "$FGATTN_KERNELS/local/site.env"

unset PYTHONPATH
# the venv activated by site.env, else this checkout's (created by `uv sync`)
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f "$FGATTN_KERNELS/.venv/bin/activate" ]; then
    source "$FGATTN_KERNELS/.venv/bin/activate"
fi

# hopper
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0;9.0a}"

export TMPDIR="${TMPDIR:-/tmp}"
mkdir -p "$TMPDIR"

# keep JIT/extension build caches inside this checkout (flashinfer kernels, xordist nn_chain ext)
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$FGATTN_KERNELS}"  # flashinfer appends .cache/flashinfer
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$FGATTN_KERNELS/.cache/torch_extensions}"
