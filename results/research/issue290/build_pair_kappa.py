"""Issue #290: the per-pair sectional curvature from the frozen assets (research artifact).

For every edge pair (a<b) appearing as a triangle side (bc_dist_sq == 1) in the frozen shards,
the table stores the number of common centres (the CN) and the mean sectional curvature over them.
Writes results/research/issue290/pair_kappa.npz + PAIR_KAPPA.json.
"""
import json
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
N = 24587

left, right, curv = [], [], []
for i in range(13):
    z = np.load(REPO / 'assets' / 'shards' / f'shard_{i:03d}.npz')
    b = z['b']; c = z['c']; bc2 = z['bc_dist_sq']
    valid = z['valid'].astype(bool)
    kv = z['curvature'].astype(np.float64)
    sel = valid & (bc2 == 1)
    a = np.minimum(b[sel], c[sel]).astype(np.int64)
    d = np.maximum(b[sel], c[sel]).astype(np.int64)
    left.append(a); right.append(d); curv.append(kv[sel])
left = np.concatenate(left); right = np.concatenate(right); curv = np.concatenate(curv)
key = left * N + right
order = np.argsort(key, kind='stable')
key = key[order]; curv = curv[order]
uniq, start, counts = np.unique(key, return_index=True, return_counts=True)
sums = np.add.reduceat(curv, start)
mean = sums / counts
np.savez_compressed(OUT / 'pair_kappa.npz', key=uniq.astype(np.int64), cn=counts.astype(np.int32),
                    mean_curvature=mean.astype(np.float64))
stats = {
    'schema': 'genrec.issue290.pair_kappa/1',
    'rows_total': int(len(key)), 'pairs': int(len(uniq)),
    'cn_mean': float(counts.mean()), 'cn_median': float(np.median(counts)),
    'curv_mean': float(mean.mean()),
    'source': 'assets/shards/* (valid & bc_dist_sq == 1)', 'N': N,
}
(OUT / 'PAIR_KAPPA.json').write_text(json.dumps(stats, indent=1) + '\n')
print(json.dumps(stats, indent=1))
