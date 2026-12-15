import os
import pathlib
import torch
import pandas as pd

from mask_merge import consecutive_merge, nn_chain_merge, windowed_merge

# directory of sparse_qkv_layer*.pt dumps (q/k captured from a dense Wan 720p run)
QKV_DIR = pathlib.Path(os.environ['QKV_DIR'])
TOPP    = 0.9
CONFIGS = [64, 32, 16]

def density(m): return m.float().mean().item()

def build_mask(q, k, blk):
    B, H, S, D = q.shape
    nq  = (S + blk - 1) // blk
    pad = nq * blk - S
    q_pad = torch.nn.functional.pad(q, (0, 0, 0, pad))
    k_pad = torch.nn.functional.pad(k, (0, 0, 0, pad))
    q_blk = q_pad.reshape(B, H, nq, blk, D).mean(dim=3)
    k_blk = k_pad.reshape(B, H, nq, blk, D).mean(dim=3)
    scores = torch.einsum('bhqd,bhkd->bhqk', q_blk, k_blk) * (D ** -0.5)
    probs  = scores.softmax(dim=-1)
    sorted_p, sorted_idx = probs.sort(dim=-1, descending=True)
    keep = (sorted_p.cumsum(dim=-1) - sorted_p) < TOPP
    return torch.zeros_like(probs, dtype=torch.bool).scatter_(-1, sorted_idx, keep)

def compute(q, k, blk):
    mask         = build_mask(q, k, blk)
    cluster_size = max(1, 128 // blk)
    return (
        density(mask),
        density(consecutive_merge(mask, cluster_size)),
        density(nn_chain_merge(mask, cluster_size)),
        density(windowed_merge(mask, cluster_size, window=4096)),
    )

cols = ['layer'] + [f'{b}x{b}_{t}' for b in CONFIGS
                    for t in ('raw', 'consecutive', 'nn_chain', 'windowed')]
hdr  = '  '.join(f'{c:>14}' for c in cols)
print(hdr)
print('-' * len(hdr))

rows  = []
files = sorted(QKV_DIR.glob('sparse_qkv_layer*.pt'),
               key=lambda p: int(p.stem.split('_layer')[1].split('_')[0]))

for pt_file in files:
    data  = torch.load(pt_file, map_location='cuda')
    q     = data['q'].cuda().float()
    k     = data['k'].cuda().float()
    layer = int(pt_file.stem.split('_layer')[1].split('_')[0])
    row   = [layer]
    for blk in CONFIGS:
        row.extend(compute(q, k, blk))
    rows.append(row)
    print('  '.join(f'{v:>14}' if isinstance(v, int) else f'{v:>14.4f}' for v in row), flush=True)

df  = pd.DataFrame(rows, columns=cols)
out = pathlib.Path(__file__).parent / 'density_results.xlsx'
df.to_excel(out, index=False)
print(f"\nSaved → {out}")
