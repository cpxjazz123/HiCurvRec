"""Issue #290 §2: the pre-registered curvature study (see CURVATURE_STUDY.md).

Temporal split inside each user's training rows: the early half builds the graph and the
sectional curvature, the late half supplies the behavioural label (the transition persisted or not).
Writes CURVATURE_STUDY.json with the per-cell AUC, the bootstrap CI and the coverage.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / 'CURVATURE_STUDY.json'
SEED = 42
rng = np.random.default_rng(SEED)

frame = pd.read_parquet(REPO / 'results/stage0_build_parquet/train.parquet')
users = frame['user'].to_numpy()
assert np.all(users[:-1] <= users[1:]), 'the frame is expected grouped by user'
hists = frame['seen_history'].to_numpy()
targets = frame['target'].to_numpy(dtype=np.int64)
trans = []
for h, t in zip(hists, targets):
    if h is None or len(h) == 0:
        continue
    trans.append((int(h[-1]), int(t)))
trans = np.asarray(trans, dtype=np.int64)
rrows = np.flatnonzero([h is not None and len(h) > 0 for h in hists])
user_of = users[rrows]

# per user temporal split at 50 %
early, late = [], []
u_start = 0
for u_end in range(1, len(user_of) + 1):
    if u_end == len(user_of) or user_of[u_end] != user_of[u_start]:
        block = trans[u_start:u_end]
        cut = max(1, len(block) // 2) if len(block) > 1 else len(block)
        early.append(block[:cut]); late.append(block[cut:])
        u_start = u_end
early = np.concatenate(early); late = np.concatenate(late)

n_items = 24587
def edge_matrix(rows, directed=True):
    r = np.asarray(rows)
    if directed:
        return sp.csr_matrix((np.ones(len(r)), (r[:, 0], r[:, 1])), shape=(n_items, n_items))
    data = np.ones(2 * len(r))
    er = np.concatenate([r[:, 0], r[:, 1]]); ec = np.concatenate([r[:, 1], r[:, 0]])
    return sp.csr_matrix((data, (er, ec)), shape=(n_items, n_items))

D = edge_matrix(early, directed=True)
U = edge_matrix(early, directed=False)
U.data[:] = 1.0; D.data[:] = 1.0
und = (U + U.T)
und.data[:] = 1.0
deg = np.asarray(und.sum(axis=1)).ravel()
deg_bucket = np.zeros(n_items, dtype=np.int64)
q = np.quantile(deg[deg > 0], [0.25, 0.5, 0.75])
deg_bucket = np.digitize(deg, q)

late_set = set(map(tuple, late.tolist()))
early_pairs = np.unique(early, axis=0)
# the candidate pairs: the early edges (both endpoints in the early graph)
strong, weak = [], []
for s, c in early_pairs:
    s, c = int(s), int(c)
    cn = int(und.getrow(s).multiply(und.getrow(c)).nnz)
    if cn < 1:
        continue
    dpat = (int(D[s, c] > 0), int(D[c, s] > 0))
    if (s, c) in late_set:
        strong.append((s, c, cn, dpat))
    else:
        weak.append((s, c, cn, dpat))

def sample_matched(strong, weak, cap=2500):
    cells = {}
    for s, c, cn, dp in weak:
        key = (int(deg_bucket[s]), min(cn, 3), dp)
        cells.setdefault(key, []).append((s, c))
    rng.shuffle(strong)
    picked_s, picked_w = [], []
    for s, c, cn, dp in strong:
        key = (int(deg_bucket[s]), min(cn, 3), dp)
        pool = cells.get(key)
        if not pool:
            continue
        w = pool[rng.integers(0, len(pool))]
        picked_s.append((s, c, key)); picked_w.append((w[0], w[1], key))
        if len(picked_s) >= cap:
            break
    return picked_s, picked_w

S, W = sample_matched(strong, weak)
print('strong candidates', len(strong), 'weak', len(weak), 'matched pairs', len(S), flush=True)

sources = sorted({p[0] for p in S} | {p[1] for p in S} | {p[0] for p in W} | {p[1] for p in W})
# the common-centre candidates need s,t and the centres from s's neighbours
neigh = [set(und.indices[und.indptr[i]:und.indptr[i + 1]].tolist()) for i in range(n_items)]
needed = set(sources)
for s, c, _ in S + W:
    needed |= neigh[s]
needed = sorted(needed)
print('bfs sources', len(needed), flush=True)
dist = {}
chunk = 256
for i in range(0, len(needed), chunk):
    idx = needed[i:i + chunk]
    dm = dijkstra(und, directed=False, unweighted=True, indices=idx)
    for k, node in enumerate(idx):
        dist[node] = dm[k].astype(np.float32)
print('distances done', flush=True)

def pair_curvature(s, c):
    centres = sorted(neigh[s] & neigh[c])
    if not centres:
        return None
    d_sc = float(dist[s][c])
    vals = []
    for m in centres:
        dm = dist[m]
        ds = dist[s]; dt = dist[c]
        ok = np.isfinite(dm)
        ref = dm[ok]
        term = (ref ** 2 + (d_sc ** 2) / 4.0
                - (ds[ok] ** 2 + dt[ok] ** 2) / 2.0)
        vals.append(float(term.mean()))
    return float(np.mean(vals))

def measure(pairs):
    out = []
    for s, c, key in pairs:
        out.append(pair_curvature(s, c))
    return out

cs = measure(S); cw = measure(W)
S = [p for p, v in zip(S, cs) if v is not None]; cs = [v for v in cs if v is not None]
W = [p for p, v in zip(W, cw) if v is not None]; cw = [v for v in cw if v is not None]
print('curvature coverage: strong', len(cs), '/', len(S) + 0, 'weak', len(cw), flush=True)

def auc(pos, neg):
    if not pos or not neg:
        return None
    p = np.asarray(pos); n = np.asarray(neg)
    allv = np.concatenate([p, n])
    ranks = pd.Series(allv).rank().to_numpy()
    rp = ranks[:len(p)].sum()
    return float((rp - len(p) * (len(p) + 1) / 2.0) / (len(p) * len(n)))

cells = {}
for (s, c, key), v in zip(S, cs):
    cells.setdefault(key, {'pos': [], 'neg': []})['pos'].append(v)
for (s, c, key), v in zip(W, cw):
    cells.setdefault(key, {'pos': [], 'neg': []})['neg'].append(v)

cell_rows = []
for key, d in sorted(cells.items(), key=lambda kv: str(kv[0])):
    a = auc(d['pos'], d['neg'])
    cell_rows.append({'degree_bucket': int(key[0]), 'cn_bucket': int(key[1]),
                      'directed_pattern': list(map(int, key[2])),
                      'n_strong': len(d['pos']), 'n_weak': len(d['neg']), 'auc': a})
valid = [r for r in cell_rows if r['auc'] is not None and r['n_strong'] >= 10 and r['n_weak'] >= 10]
agg = (float(np.average([r['auc'] for r in valid],
                       weights=[r['n_strong'] + r['n_weak'] for r in valid])) if valid else None)
# bootstrap over the kept pairs within the cells
boot = []
if valid:
    for _ in range(400):
        aa = []
        ww = []
        for key, d in cells.items():
            if len(d['pos']) < 10 or len(d['neg']) < 10:
                continue
            pi = rng.integers(0, len(d['pos']), len(d['pos']))
            ni = rng.integers(0, len(d['neg']), len(d['neg']))
            a = auc([d['pos'][i] for i in pi], [d['neg'][i] for i in ni])
            aa.append(a); ww.append(len(pi) + len(ni))
        boot.append(float(np.average(aa, weights=ww)))
lo, hi = (float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))) if boot else (None, None)

direction = {}
for pat in sorted({tuple(map(int, r['directed_pattern'])) for r in valid}):
    rows = [r for r in valid if tuple(map(int, r['directed_pattern'])) == pat]
    a = float(np.average([r['auc'] for r in rows], weights=[r['n_strong'] + r['n_weak'] for r in rows]))
    direction[str(pat)] = {'auc': a,
                           'rule': ('HIGHER' if a > 0.5 and a - (hi - lo) / 2 > 0.5 else
                                    'LOWER' if a < 0.5 and a + (hi - lo) / 2 < 0.5 else 'NONE')}

out = {
    'schema': 'genrec.issue290.curvature_study/1',
    'split': {'early': int(len(early)), 'late': int(len(late)), 'rows': int(len(frame))},
    'graph_early': {'nodes_with_edges': int((deg > 0).sum()), 'undirected_edges': int(und.nnz // 2)},
    'candidates': {'strong': len(strong), 'weak': len(weak), 'matched': len(S)},
    'coverage': {'strong': len(cs), 'weak': len(cw)},
    'cells': cell_rows,
    'aggregate_auc': agg, 'bootstrap_ci': [lo, hi],
    'direction_by_pattern': direction,
}
OUT.write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps({k: out[k] for k in ('aggregate_auc', 'bootstrap_ci', 'direction_by_pattern', 'coverage')}, indent=1))
