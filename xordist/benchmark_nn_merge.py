import math
import time
import torch

from mask_merge import xor_topk, windowed_merge, _nn_chain_ext

# ── config ───────────────────────────────────────────────────────────────────
H       = 40
SEQ     = 75600
BQ      = 16    # Q block size
BK      = 16    # K block size
B       = 1
K_NN    = 32
CS      = 128//BQ     # cluster size
REPEATS = 3
DENSITY = 0.3
DEVICE  = 'cuda'
# ─────────────────────────────────────────────────────────────────────────────

nq = math.ceil(SEQ / BQ)
nk = math.ceil(SEQ / BK)
M  = B * H * nq
S  = nk

print(f"H={H}  SEQ={SEQ}  BQ={BQ}  BK={BK}")
print(f"nq={nq}  nk={nk}  M=B*H*nq={M}  S={S}")
print()

torch.manual_seed(0)
mask    = torch.rand(M, S, device=DEVICE) < DENSITY
kv_mask = mask.reshape(B, H, nq, S)
k       = min(K_NN, M - 1)


# ── helpers ───────────────────────────────────────────────────────────────────

def cuda_time(fn):
    fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(REPEATS):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    return min(times)

def cpu_time(fn):
    fn()
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e3)
    return min(times)

def avg_intra_hamming(flat, order):
    groups = flat[order].reshape(-1, CS, S)
    total, count = 0.0, 0
    for i in range(CS):
        for j in range(i + 1, CS):
            total += (groups[:, i] ^ groups[:, j]).sum(-1).float().mean().item()
            count += 1
    return total / count

def merged_density(merged):
    return merged.float().mean().item()


# ── compute orders & merged masks ─────────────────────────────────────────────

identity_order = torch.arange(M, device=DEVICE)
_, topk_idx    = xor_topk(mask, k=k)
nn_ord         = _nn_chain_ext.nn_chain_cpu(topk_idx.cpu()).to(DEVICE)

con_merged  = mask.reshape(-1, CS, S).any(dim=1)
nn_merged   = mask[nn_ord].reshape(-1, CS, S).any(dim=1)
win_merged  = windowed_merge(kv_mask, CS, k=k)


# ── timing ────────────────────────────────────────────────────────────────────

t_triton = cuda_time(lambda: xor_topk(mask, k=k))
t_chain  = cpu_time(lambda: _nn_chain_ext.nn_chain_cpu(topk_idx.cpu()))
t_win    = cuda_time(lambda: windowed_merge(kv_mask, CS, k=k, window=4096))

q_con = avg_intra_hamming(mask, identity_order)
q_nn  = avg_intra_hamming(mask, nn_ord)

# ── results ───────────────────────────────────────────────────────────────────

W = 30
print(f"{'method':<{W}}  {'ms':>8}  {'avg intra-hamming':>18}  {'merged density':>14}")
print('-' * (W + 46))
print(f"{'consecutive':<{W}}  {'—':>8}  {q_con:>18.2f}  {merged_density(con_merged):>14.4f}")
print(f"{'windowed_merge':<{W}}  {t_win:>8.2f}  {'—':>18}  {merged_density(win_merged):>14.4f}")
print(f"{'xor_topk (triton)':<{W}}  {t_triton:>8.2f}")
print(f"{'nn_chain':<{W}}  {t_chain:>8.2f}  {q_nn:>18.2f}  {merged_density(nn_merged):>14.4f}")
print()
print(f"{'total (triton+chain)':<{W}}  {t_triton+t_chain:>8.2f}")
print(f"{'total (windowed_merge)':<{W}}  {t_win:>8.2f}")
