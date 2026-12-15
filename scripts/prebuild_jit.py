"""Compile the JIT kernels/extensions the microbenchmarks need, without a GPU.

Run without a GPU (scripts/prebuild_jit.sh) so GPU runs only do timing:
  - FlashInfer FA3 prefill module used by VariableBlockSparseAttentionWrapper
    (bf16 q/kv/o, int32 indices, head_dim 128) -> $FLASHINFER_WORKSPACE_BASE/.cache/flashinfer
  - xordist nn_chain C++ extension (XOR mask merge)  -> $TORCH_EXTENSIONS_DIR
Triton kernels still compile on first launch on the GPU (seconds).
"""
import os
import sys
import time

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

t0 = time.time()
from flashinfer.prefill import get_batch_prefill_module

# args: backend, dtype_q, dtype_kv, dtype_o, dtype_idx, head_dim_qk, head_dim_vo,
#       pos_encoding_mode, use_sliding_window, use_logits_soft_cap, use_fp16_qk_reduction
get_batch_prefill_module(
    "fa3", torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.int32, 128, 128, 0, False, False, False
)
print(f"flashinfer fa3 bf16 prefill module ready ({time.time() - t0:.0f}s)", flush=True)

t0 = time.time()
sys.path.insert(0, os.path.join(ROOT, "xordist"))
from mask_merge import _nn_chain_ext  # noqa: E402  (builds on import)

print(f"xordist nn_chain ext ready: {_nn_chain_ext.__file__} ({time.time() - t0:.0f}s)", flush=True)
