import sys

# from svg.kmeans_utils import dynamic_block_sparse_fwd_flashinfer, density_calculation


import torch
import flashinfer
import time
import numpy as np


_workspace_buffer = None

def _get_workspace():
    global _workspace_buffer
    if _workspace_buffer is None:
        _workspace_buffer = torch.empty(4 * 256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    return _workspace_buffer


def _kv_to_bsr(kv_lengths_h_q: torch.Tensor, kv_indices_h_q_k: torch.Tensor):
    """Convert per-head kv_lengths + kv_indices to BSR (CSR) format.

    indptr is head-major: row i corresponds to (h=i//n_q, q=i%n_q).

    Returns:
        indptr  : [H * n_q + 1] int32
        indices : [nnz]         int32
    """
    H, n_q = kv_lengths_h_q.shape
    max_k = kv_indices_h_q_k.shape[-1]
    counts = kv_lengths_h_q.reshape(-1).to(torch.int32)
    indptr = torch.zeros(H * n_q + 1, dtype=torch.int32, device=kv_lengths_h_q.device)
    indptr[1:] = counts.cumsum(0)
    pos = torch.arange(max_k, device=kv_lengths_h_q.device)
    valid = pos[None, None, :] < kv_lengths_h_q.unsqueeze(-1)  # [H, n_q, max_k]
    indices = kv_indices_h_q_k[valid].to(torch.int32)
    return indptr, indices


def _kv_lengths_to_bsr_prefix(kv_lengths_h_q: torch.Tensor):
    """Convert dense-prefix kv_lengths [H, n_q] to BSR format (blocks 0..length-1)."""
    H, n_q = kv_lengths_h_q.shape
    device = kv_lengths_h_q.device
    counts = kv_lengths_h_q.reshape(-1).to(torch.int32)
    indptr = torch.zeros(H * n_q + 1, dtype=torch.int32, device=device)
    indptr[1:] = counts.cumsum(0)
    max_k = int(counts.max().item()) if counts.numel() > 0 else 0
    if max_k == 0:
        return indptr, torch.zeros(0, dtype=torch.int32, device=device)
    k_idx = torch.arange(max_k, device=device)
    valid = k_idx[None, None, :] < kv_lengths_h_q.unsqueeze(-1)  # [H, n_q, max_k]
    indices = k_idx[None, None, :].expand(H, n_q, max_k)[valid].to(torch.int32)
    return indptr, indices


# ---------------------------------------------------------------------------
# Sliced attention via FlashInfer BlockSparseAttentionWrapper (BSR/CSR format)
# ---------------------------------------------------------------------------

def blocksparse_init(q, k, v, block_size=128, col_block_size=128):
    """Pre-allocate buffers for BlockSparseAttentionWrapper (fixed block sizes, BSR format).

    Same external interface as vectorsparse_init — the returned plan() callable
    accepts (kv_lengths, kv_indices) and returns a zero-arg run().

    Args:
        q, k, v        : (batch, seqlen, heads, head_dim) — heads-last layout
        block_size     : Q-block size (rows).
        col_block_size : K-block size (columns).

    Returns:
        plan(kv_lengths, kv_indices=None) -> run()
    """
    batch, seqlen_q, heads, head_dim = q.shape
    seqlen_k = k.shape[1]
    workspace = _get_workspace()

    wrappers, qs, ks, vs = [], [], [], []
    for b in range(batch):
        wrappers.append(flashinfer.BlockSparseAttentionWrapper(workspace, backend="fa3"))
        qs.append(q[b].transpose(0, 1).contiguous())  # [heads, seqlen_q, head_dim]
        ks.append(k[b].transpose(0, 1).contiguous())  # [heads, seqlen_k, head_dim]
        vs.append(v[b].transpose(0, 1).contiguous())  # [heads, seqlen_k, head_dim]

    out = torch.empty_like(q)

    def plan(kv_lengths, kv_indices=None):
        for b in range(batch):
            if kv_indices is not None:
                indptr, indices = _kv_to_bsr(kv_lengths[b], kv_indices[b])
            else:
                indptr, indices = _kv_lengths_to_bsr_prefix(kv_lengths[b])

            wrappers[b].plan(
                indptr,
                indices,
                seqlen_q,
                seqlen_k,
                block_size,
                col_block_size,
                num_qo_heads=heads,
                num_kv_heads=heads,
                head_dim=head_dim,
                q_data_type=q.dtype,
            )

        def run():
            for b, (wrapper, q_b, k_b, v_b) in enumerate(zip(wrappers, qs, ks, vs)):
                out[b] = wrapper.run(q_b, k_b, v_b).transpose(0, 1)
            return out

        return run

    return plan


def blocksparse_plan(q, k, v, kv_lengths, kv_indices=None, block_size=128, col_block_size=128):
    """Combine init + plan in one call. For repeated re-planning prefer blocksparse_init."""
    return blocksparse_init(q, k, v, block_size, col_block_size)(kv_lengths, kv_indices)


def blocksparse_sliced_attention(q, k, v, kv_lengths, kv_indices=None, block_size=128, col_block_size=128):
    """Plan and run BlockSparse attention in one shot."""
    return blocksparse_plan(q, k, v, kv_lengths, kv_indices, block_size, col_block_size)()


# ---------------------------------------------------------------------------
# Sliced attention via FlashInfer VariableBlockSparseAttentionWrapper
# ---------------------------------------------------------------------------


def vectorsparse_init(q, k, v, block_size=128, col_block_size=1):
    """Pre-allocate all buffers that are independent of the attention mask.

    Call this once for a fixed (q, k, v, block_size, col_block_size) configuration.
    The returned plan() callable only pays the cost of building the mask and
    calling wrapper.plan() — no tensor allocations, no transposes.

    Args:
        q, k, v        : (batch, seqlen, heads, head_dim)  -- heads-last layout
        block_size     : Q-block size (rows).
        col_block_size : K-block size (columns). 1 = vector-sparse, >1 = block-sparse.
                         seqlen_k must be divisible by col_block_size.

    Returns:
        plan(kv_lengths, kv_indices=None) -> run()
        kv_lengths / kv_indices index K-*blocks*, not K-tokens.
    """
    batch, _, heads, head_dim = q.shape
    seqlen_k = k.shape[1]
    assert seqlen_k % col_block_size == 0, "seqlen_k must be divisible by col_block_size"
    num_k_blocks = seqlen_k // col_block_size
    workspace = _get_workspace()

    # Fixed block-size descriptors (independent of the mask)
    block_col_sz = torch.full((heads, num_k_blocks), col_block_size, dtype=torch.int32, device=q.device)

    # One wrapper + transposed tensor + output buffer per batch element
    wrappers, qs, ks, vs = [], [], [], []
    for b in range(batch):
        wrappers.append(flashinfer.VariableBlockSparseAttentionWrapper(workspace, backend="fa3"))
        qs.append(q[b].transpose(0, 1).contiguous())
        ks.append(k[b].transpose(0, 1).contiguous())
        vs.append(v[b].transpose(0, 1).contiguous())

    out = torch.empty_like(q)

    # block_mask_map and block_row_sz depend on num_q_blocks (from kv_lengths),
    # so they are allocated lazily on the first plan() call.
    _state = {"block_mask_maps": None, "block_row_sz": None, "last_num_q_blocks": None}

    def plan(kv_lengths, kv_indices=None):
        num_q_blocks = kv_lengths.shape[2]

        if num_q_blocks != _state["last_num_q_blocks"]:
            _state["block_row_sz"] = torch.full(
                (heads, num_q_blocks), block_size, dtype=torch.int32, device=q.device
            )
            _state["block_mask_maps"] = [
                torch.zeros(heads, num_q_blocks, num_k_blocks, dtype=torch.bool, device=q.device)
                for _ in range(batch)
            ]
            _state["last_num_q_blocks"] = num_q_blocks

        block_row_sz = _state["block_row_sz"]
        block_mask_maps = _state["block_mask_maps"]

        for b in range(batch):
            bmm = block_mask_maps[b]
            bmm.fill_(False)
            if kv_indices is not None:
                # kv_indices are K-block indices in [0, num_k_blocks)
                bmm.scatter_(2, kv_indices[b].long(), True)
            else:
                # kv_lengths counts K-blocks
                kv_blk_idx = torch.arange(num_k_blocks, device=q.device)
                bmm.copy_(kv_blk_idx[None, None, :] < kv_lengths[b].unsqueeze(-1).long())

            wrappers[b].plan(
                block_mask_map=bmm,
                block_row_sz=block_row_sz,
                block_col_sz=block_col_sz,
                num_qo_heads=heads,
                num_kv_heads=heads,
                head_dim=head_dim,
                q_data_type=q.dtype,
            )

        def run():
            for b, (wrapper, q_b, k_b, v_b) in enumerate(zip(wrappers, qs, ks, vs)):
                out[b] = wrapper.run(q_b, k_b, v_b).transpose(0, 1)
            return out

        return run

    return plan


def vectorsparse_plan(q, k, v, kv_lengths, kv_indices=None, block_size=128, col_block_size=1):
    """Plan sparse attention and return a zero-argument callable that runs the kernel.

    Combines init + plan in one call. For repeated re-planning over the same
    q/k/v tensors, prefer vectorsparse_init() to avoid redundant allocations.

    Returns: callable () -> out tensor
    """
    return vectorsparse_init(q, k, v, block_size, col_block_size)(kv_lengths, kv_indices)


def vectorsparse_sliced_attention(q, k, v, kv_lengths, kv_indices=None, block_size=128, col_block_size=1):
    """Plan and run sliced attention in one shot.

    For benchmarking, prefer vectorsparse_plan() to avoid replanning on every call.

    Args:
        q, k, v        : (batch, seqlen, heads, head_dim)  -- heads-last layout
        block_size     : Q-block size.
        col_block_size : K-block size. kv_lengths/kv_indices index K-blocks.
        kv_lengths     : (batch, heads, num_q_blocks)  int32 — K-block counts.
        kv_indices     : (batch, heads, num_q_blocks, num_indices)  int64  [optional]
                         K-block indices in [0, seqlen_k // col_block_size).

    Returns:
        out : (batch, seqlen_q, heads, head_dim)
    """
    return vectorsparse_plan(q, k, v, kv_lengths, kv_indices, block_size, col_block_size)()


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------

def benchmark_xformers_dense(H, Q_len, K_len, head_dim, num_iters=100):
    """Dense attention via xformers (bfloat16)."""
    import xformers
    import xformers.ops

    B = 1
    q = torch.randn([B, H, Q_len, head_dim], dtype=torch.bfloat16, device="cuda")
    k = torch.randn([B, H, K_len, head_dim], dtype=torch.bfloat16, device="cuda")
    v = torch.randn([B, H, K_len, head_dim], dtype=torch.bfloat16, device="cuda")

    for _ in range(10):
        xformers.ops.memory_efficient_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    torch.cuda.synchronize()

    start = time.time()
    for _ in range(num_iters):
        xformers.ops.memory_efficient_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    torch.cuda.synchronize()
    elapsed = (time.time() - start) / num_iters * 1000
    print(f"xformers dense   (bfloat16): {elapsed:.3f} ms")
    return elapsed


def benchmark_flashinfer_dense(H, Q_len, K_len, head_dim, dtype, num_iters=50):
    """Dense attention via flashinfer.single_prefill_with_kv_cache (same dtype as vectorsparse)."""
    q = torch.randn(Q_len, H, head_dim, dtype=dtype, device="cuda")
    k = torch.randn(K_len, H, head_dim, dtype=dtype, device="cuda")
    v = torch.randn(K_len, H, head_dim, dtype=dtype, device="cuda")

    for _ in range(10):
        flashinfer.single_prefill_with_kv_cache(q, k, v)
    torch.cuda.synchronize()

    start = time.time()
    for _ in range(num_iters):
        flashinfer.single_prefill_with_kv_cache(q, k, v)
    torch.cuda.synchronize()
    elapsed = (time.time() - start) / num_iters * 1000
    print(f"flashinfer dense ({dtype}):  {elapsed:.3f} ms")
    return elapsed


def benchmark_different_densities():
    """Benchmark vectorsparse attention across density levels.

    Speedup is reported vs the flashinfer dense baseline (same dtype, same config)
    so the comparison is apples-to-apples. xformers dense is printed separately
    as a wall-clock reference.
    """
    print("\n" + "=" * 70)
    print("BENCHMARKING DIFFERENT DENSITY LEVELS")
    print("=" * 70 + "\n")

    H = 12 * 2
    K_len = 32768
    head_dim = 128
    Q_BLOCK_SIZE = 128
    K_BLOCK_SIZE = 64
    Q_len = 32768
    Q_len = Q_len + Q_len % Q_BLOCK_SIZE
    num_q_blocks = Q_len // Q_BLOCK_SIZE
    num_k_blocks = K_len // K_BLOCK_SIZE
    dtype = torch.float16
    num_iters = 50

    print(f"Config: {H} heads, Q={Q_len}, K={K_len}, head_dim={head_dim}, dtype={dtype}")
    print(f"Blocks: {num_q_blocks} Q-blocks x {Q_BLOCK_SIZE}, {num_k_blocks} K-blocks x {K_BLOCK_SIZE}")
    print(f"block_mask_map size: ({H}, {num_q_blocks}, {num_k_blocks}) = "
          f"{H * num_q_blocks * num_k_blocks / 1e6:.1f}M bools\n")

    xformers_time = benchmark_xformers_dense(H, Q_len, K_len, head_dim)
    dense_time = benchmark_flashinfer_dense(H, Q_len, K_len, head_dim, dtype, num_iters)

    densities = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    q = torch.randn(1, Q_len, H, head_dim, dtype=dtype, device="cuda")
    k = torch.randn(1, K_len, H, head_dim, dtype=dtype, device="cuda")
    v = torch.randn(1, K_len, H, head_dim, dtype=dtype, device="cuda")

    print(f"\n{'Density':<10} {'Sparsity':<10} {'KV tokens':<12} {'run':<10} {'plan+run':<12} {'init+plan+run':<16} {'vs flashinfer':<16} {'vs xformers'}")
    print("-" * 100)

    for density in densities:
        kv_blks = max(1, round(density * num_k_blocks))
        kv_lengths = torch.full((1, H, num_q_blocks), kv_blks, dtype=torch.int32, device="cuda")
        # kv_indices are K-block indices in [0, num_k_blocks)
        kv_indices = torch.randint(0, num_k_blocks, (1, H, num_q_blocks, kv_blks), dtype=torch.int64, device="cuda")

        # --- run-only: plan once, benchmark kernel only ---
        run = vectorsparse_plan(q, k, v, kv_lengths, kv_indices=kv_indices,
                                block_size=Q_BLOCK_SIZE, col_block_size=K_BLOCK_SIZE)
        for _ in range(10):
            run()
        torch.cuda.synchronize()

        start = time.time()
        for _ in range(num_iters):
            run()
        torch.cuda.synchronize()
        elapsed_run = (time.time() - start) / num_iters * 1000

        # --- plan+run: init once, benchmark plan+kernel per call ---
        lean_plan = vectorsparse_init(q, k, v, block_size=Q_BLOCK_SIZE, col_block_size=K_BLOCK_SIZE)
        for _ in range(5):
            lean_plan(kv_lengths, kv_indices)()
        torch.cuda.synchronize()

        start = time.time()
        for _ in range(num_iters):
            lean_plan(kv_lengths, kv_indices)()
        torch.cuda.synchronize()
        elapsed_plan_run = (time.time() - start) / num_iters * 1000

        # --- init+plan+run: everything per call ---
        for _ in range(5):
            vectorsparse_plan(q, k, v, kv_lengths, kv_indices=kv_indices,
                              block_size=Q_BLOCK_SIZE, col_block_size=K_BLOCK_SIZE)()
        torch.cuda.synchronize()

        start = time.time()
        for _ in range(num_iters):
            vectorsparse_plan(q, k, v, kv_lengths, kv_indices=kv_indices,
                              block_size=Q_BLOCK_SIZE, col_block_size=K_BLOCK_SIZE)()
        torch.cuda.synchronize()
        elapsed_init_plan_run = (time.time() - start) / num_iters * 1000

        sparsity = 1.0 - density
        kv_tokens = kv_blks * K_BLOCK_SIZE
        print(
            f"{density*100:>5.1f}%    {sparsity*100:>5.1f}%    {kv_tokens:>8}     "
            f"{elapsed_run:>6.3f}    {elapsed_plan_run:>8.3f}    {elapsed_init_plan_run:>11.3f}      "
            f"{dense_time/elapsed_run:>6.2f}x          {1./(xformers_time/elapsed_run):>6.2f}x"
        )


if __name__ == "__main__":
    print("=" * 70)
    print("VECTOR-SPARSE ATTENTION BENCHMARK")
    print("=" * 70 + "\n")

    benchmark_different_densities()

    print("\n" + "=" * 70)
    print("Benchmark complete!")
    print("=" * 70)
