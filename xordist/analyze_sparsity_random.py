import torch
import pandas as pd
import pathlib

from mask_merge import consecutive_merge, nn_chain_merge, windowed_merge

B, H     = 1, 12
SEQ_LEN  = 32768

DENSITIES = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
CONFIGS   = [64, 32, 16]   # block sizes (mirrors analyze_density.py)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def density(m: torch.Tensor) -> float:
    return m.float().mean().item()


def random_mask(prob: float, blk: int) -> torch.Tensor:
    """[B,H,N,N] bool mask where N=SEQ_LEN//blk and each entry is True with probability `prob`."""
    N = SEQ_LEN // blk
    return torch.rand(B, H, N, N, device=DEVICE) < prob


def compute(prob: float, blk: int) -> tuple:
    mask         = random_mask(prob, blk)
    cluster_size = max(1, 128 // blk)
    N            = SEQ_LEN // blk
    return (
        density(mask),
        density(consecutive_merge(mask, cluster_size)),
        density(nn_chain_merge(mask, cluster_size)),
        density(windowed_merge(mask, cluster_size, window=min(8192, B * H * N))),
    )


MERGE_COLS = ['raw', 'consecutive', 'nn_chain', 'windowed']
cols       = ['target_density'] + MERGE_COLS

all_dfs = {}
for blk in CONFIGS:
    N   = SEQ_LEN // blk
    print(f"\n=== block size {blk}x{blk}  (N={N}) ===")
    hdr = '  '.join(f'{c:>18}' for c in cols)
    print(hdr)
    print('-' * len(hdr))

    rows = []
    for prob in DENSITIES:
        vals = compute(prob, blk)
        row  = [prob, *vals]
        rows.append(row)
        print('  '.join(f'{v:>18.4f}' for v in row), flush=True)

    all_dfs[blk] = pd.DataFrame(rows, columns=cols)

out = pathlib.Path(__file__).parent / 'sparsity_random_results.xlsx'
with pd.ExcelWriter(out) as writer:
    for blk, df in all_dfs.items():
        df.to_excel(writer, sheet_name=f'blk{blk}', index=False)
print(f"\nSaved → {out}")
