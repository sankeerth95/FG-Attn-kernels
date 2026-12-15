import time
import torch
import math
from flash_attn_interface import flash_attn_func, _flash_attn_forward


kBlockM = 128  # SM90 hdim128 non-causal


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def kv_to_paged(k, v, page_size=1):
    """Convert plain K, V tensors to paged format with a sequential page table.

    k, v : (batch, seqlen_k, heads, head_dim)
    Returns:
        k_paged  : (batch * num_pages_per_seq, page_size, heads, head_dim)
        v_paged  : same shape
        page_table_2d : (batch, num_pages_per_seq)  -- sequential, no permutation
    """
    batch, seqlen_k, heads, head_dim = k.shape
    assert seqlen_k % page_size == 0, "seqlen_k must be divisible by page_size"
    num_pages_per_seq = seqlen_k // page_size
    num_pages_total = batch * num_pages_per_seq

    k_paged = k.reshape(num_pages_total, page_size, heads, head_dim)
    v_paged = v.reshape(num_pages_total, page_size, heads, head_dim)

    # page_table_2d[b, i] = b * num_pages_per_seq + i  (identity mapping)
    page_table_2d = torch.arange(num_pages_total, dtype=torch.int32, device=k.device) \
                        .reshape(batch, num_pages_per_seq)

    return k_paged, v_paged, page_table_2d


def make_page_table_4d(page_table_2d, heads, num_q_blocks):
    """Expand 2D page table to the 4D shape expected by sliced attention.

    Output: (batch, heads, num_q_blocks, num_pages_per_seq)
    All Q-blocks and heads share the same page mapping; kv_lengths controls
    how many pages each Q-block actually reads.
    """
    batch, num_pages_per_seq = page_table_2d.shape
    return (page_table_2d[:, None, None, :]
            .expand(batch, heads, num_q_blocks, num_pages_per_seq)
            .contiguous())


def make_sliced_inputs(batch, heads, seqlen_q, seqlen_k, head_dim, page_size, device, dtype,
                       kv_len_per_block=None):
    """Generate Q, K, V and build the paged structures needed by the kernel.

    K and V are plain (batch, seqlen_k, heads, head_dim) tensors -- the logical
    interface.  The conversion to paged format happens here internally.

    kv_len_per_block : (batch, heads, num_q_blocks) int32 tensor, or None
                       (all Q-blocks see the full seqlen_k).
    Returns:
        q, k, v          -- plain tensors (logical interface / torch reference input)
        k_paged, v_paged -- paged tensors for the kernel
        page_table_4d    -- (batch, heads, num_q_blocks, num_pages_per_seq)
        kv_lengths       -- (batch, heads, num_q_blocks) int32
    """
    num_q_blocks = math.ceil(seqlen_q / kBlockM)

    q = torch.randn(batch, seqlen_q, heads, head_dim, device=device, dtype=dtype)
    k = torch.randn(batch, seqlen_k, heads, head_dim, device=device, dtype=dtype)
    v = torch.randn(batch, seqlen_k, heads, head_dim, device=device, dtype=dtype)

    k_paged, v_paged, page_table_2d = kv_to_paged(k, v, page_size)
    page_table_4d = make_page_table_4d(page_table_2d, heads, num_q_blocks)

    if kv_len_per_block is None:
        kv_lengths = torch.full((batch, heads, num_q_blocks), seqlen_k,
                                dtype=torch.int32, device=device)
    else:
        kv_lengths = kv_len_per_block

    return q, k, v, k_paged, v_paged, page_table_4d, kv_lengths


def flash_fwd(q, k_paged, v_paged, page_table_4d, kv_lengths, head_dim):
    return _flash_attn_forward(
        q, k_paged, v_paged,
        None, None,          # k_new, v_new
        None, None,          # qv, out
        None, None, None,    # cu_seqlens_q/k/k_new
        None, None,          # seqused_q/k
        None, None,          # max_seqlen_q/k
        page_table_4d, None, None,  # page_table, kv_batch_idx, leftpad_k
        None, None, None,    # rotary_cos/sin, seqlens_rotary
        softmax_scale=head_dim ** (-0.5),
        causal=False,
        attention_chunk=0,
        softcap=0.0,
        kv_lengths=kv_lengths,
    )


def torch_ref(q, k, v, kv_lengths):
    """Reference attention directly from plain K, V tensors.

    For each (batch, head, Q-block), attends to the first
    kv_lengths[b, h, m] tokens of K and V.

    q : (batch, seqlen_q, heads, head_dim)
    k : (batch, seqlen_k, heads, head_dim)
    v : (batch, seqlen_k, heads, head_dim)
    kv_lengths : (batch, heads, num_q_blocks) int32
    """
    batch, seqlen_q, heads, head_dim = q.shape
    num_q_blocks = kv_lengths.shape[2]
    scale = head_dim ** (-0.5)

    out = torch.zeros_like(q, dtype=torch.float32)

    for m in range(num_q_blocks):
        q_start = m * kBlockM
        q_end = min(q_start + kBlockM, seqlen_q)
        q_block = q[:, q_start:q_end, :, :].float()   # (b, bM, h, d)

        for b in range(batch):
            for h in range(heads):
                kv_len = kv_lengths[b, h, m].item()
                k_bh = k[b, :kv_len, h, :].float()    # (kv_len, d)
                v_bh = v[b, :kv_len, h, :].float()
                q_bh = q_block[b, :, h, :]             # (bM, d)

                scores = torch.einsum('md,nd->mn', q_bh, k_bh) * scale
                attn = torch.softmax(scores, dim=-1)
                out[b, q_start:q_end, h, :] = attn @ v_bh

    return out.to(q.dtype)


# ---------------------------------------------------------------------------
# Correctness check (small seqlen to keep torch reference tractable)
# ---------------------------------------------------------------------------

print("=" * 60)
print("Correctness check")
print("=" * 60)

chk_batch, chk_heads, chk_seqlen, chk_head_dim = 1, 8, 640, 128
chk_page_size = 1
device, dtype = 'cuda', torch.bfloat16

q_c, k_c, v_c, k_paged_c, v_paged_c, page_table_c, kv_lengths_c = make_sliced_inputs(
    chk_batch, chk_heads, chk_seqlen, chk_seqlen, chk_head_dim, chk_page_size, device, dtype)

out_flash, _, *_ = flash_fwd(q_c, k_paged_c, v_paged_c, page_table_c, kv_lengths_c, chk_head_dim)
out_ref = torch_ref(q_c, k_c, v_c, kv_lengths_c)

abs_diff = (out_flash.float() - out_ref.float()).abs()
print(f"  max  |flash - ref| = {abs_diff.max().item():.6f}")
print(f"  mean |flash - ref| = {abs_diff.mean().item():.6f}")
assert abs_diff.max().item() < 1e-2, "Correctness check FAILED"
print("  PASSED")

# Variable kv_lengths: Q-block m sees (m+1)/num_q_blocks * seqlen tokens
num_q_blocks_c = math.ceil(chk_seqlen / kBlockM)
kv_len_vary = torch.tensor(
    [[[round((m + 1) / num_q_blocks_c * chk_seqlen) for m in range(num_q_blocks_c)]
      for _ in range(chk_heads)]
     for _ in range(chk_batch)],
    dtype=torch.int32, device=device)

out_flash_v, _, *_ = flash_fwd(q_c, k_paged_c, v_paged_c, page_table_c, kv_len_vary, chk_head_dim)
out_ref_v = torch_ref(q_c, k_c, v_c, kv_len_vary)

abs_diff_v = (out_flash_v.float() - out_ref_v.float()).abs()
print(f"  [variable kv_lengths] max  |flash - ref| = {abs_diff_v.max().item():.6f}")
print(f"  [variable kv_lengths] mean |flash - ref| = {abs_diff_v.mean().item():.6f}")
assert abs_diff_v.max().item() < 1e-2, "Variable-kv_lengths correctness check FAILED"
print("  PASSED")


# ---------------------------------------------------------------------------
# Benchmark (large seqlen)
# ---------------------------------------------------------------------------

print()
print("=" * 60)
print("Benchmark")
print("=" * 60)

batch = 1
heads = 40
seqlen = 75600
head_dim = 128
page_size = 1

q, k, v, k_paged, v_paged, page_table, kv_lengths = make_sliced_inputs(
    batch, heads, seqlen, seqlen, head_dim, page_size, device, dtype)
print(f"  page_table shape : {page_table.shape}")
print(f"  kv_lengths shape : {kv_lengths.shape}")

# warmup
for _ in range(3):
    flash_fwd(q, k_paged, v_paged, page_table, kv_lengths, head_dim)

N = 20
torch.cuda.synchronize()
start = time.time()
for _ in range(N):
    flash_fwd(q, k_paged, v_paged, page_table, kv_lengths, head_dim)
torch.cuda.synchronize()
end = time.time()
print(f"  FLASH Attention 3 (sliced) time: {(end - start) / N * 1000:.2f} ms per run")
