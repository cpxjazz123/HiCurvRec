"""Issue #1147: signed reciprocal-graph F_orth centered-Borda rerank, inference only.

The candidate dump and graph are frozen by #1146/#1143. No model, SID, target,
or training code is imported or modified.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path('/fs04/ar57/wenyu/GeneRec')
OUT = Path(__file__).resolve().parent
DUMP = ROOT / 'results/research/issue1146/export/candidate_dump.jsonl'
GRAPH = ROOT / 'assets/behavior_graph_2018/forward.npz'
DUMP_SHA = '8f475f4aff3f22e05ab5be01dad71dc4f6a11d9cc8ea2b24495d3bd4e2f1fb71'
GRAPH_SHA = '775f99b72897e3b3045d81b31fc0432f5e936da2aec3b1eb67524ba6267ba0fc'
BASE_HITS = 2136
SEEDS = (42, 43, 44)
PERMUTATIONS = 200
K = 10
N_SLOTS = 20


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_graph(path: Path = GRAPH) -> dict:
    if sha256(path) != GRAPH_SHA:
        raise ValueError('frozen graph sha256 mismatch')
    with np.load(path, allow_pickle=False) as data:
        values = np.asarray(data['data'], dtype=np.float64)
        indices = np.asarray(data['indices'], dtype=np.int64)
        indptr = np.asarray(data['indptr'], dtype=np.int64)
        shape = tuple(int(x) for x in data['shape'])
    n = shape[0]
    if shape != (n, n) or indptr.shape != (n + 1,) or int(indptr[-1]) != len(indices):
        raise ValueError('invalid forward CSR')
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    b = sparse.csr_matrix((np.ones_like(values), (rows, indices)), shape=shape)
    b.setdiag(0.0)
    b.eliminate_zeros()
    a = b.multiply(b.T).tocsr()
    a.setdiag(0.0)
    a.eliminate_zeros()
    if (a - a.T).nnz != 0:
        raise ValueError('reciprocal graph is not symmetric')
    degree = np.asarray(a.sum(axis=1)).ravel().astype(np.float64)
    upper = sparse.triu(a, k=1).tocoo()
    edge_rows = np.asarray(upper.row, dtype=np.int64)
    edge_cols = np.asarray(upper.col, dtype=np.int64)
    triangles = np.asarray((a @ a)[edge_rows, edge_cols]).ravel().astype(np.float64)
    curvature = 4.0 - degree[edge_rows] - degree[edge_cols] + 3.0 * triangles
    strata = np.stack([np.minimum(degree[edge_rows], degree[edge_cols]),
                       np.maximum(degree[edge_rows], degree[edge_cols])], axis=1).astype(np.int64)
    _, stratum_ids = np.unique(strata, axis=0, return_inverse=True)
    counts = np.bincount(stratum_ids, minlength=stratum_ids.max() + 1).astype(np.float64)
    means = np.bincount(stratum_ids, weights=curvature, minlength=len(counts)) / counts
    orth = curvature - means[stratum_ids]
    keys = np.minimum(edge_rows, edge_cols) * n + np.maximum(edge_rows, edge_cols)
    return {
        'edge_keys': keys,
        'edge_values': orth,
        'stratum_ids': stratum_ids,
        'degree': degree,
        'n_nodes': n,
        'n_edges': int(len(keys)),
        'n_valid_nodes': int((degree > 0).sum()),
    }


def _item_array(row: dict) -> tuple[np.ndarray, np.ndarray, int]:
    candidates = row['topk']
    if len(candidates) != N_SLOTS:
        raise ValueError(f"row {row.get('global_row')} has {len(candidates)} slots")
    items = np.asarray([int(c['item']) for c in candidates], dtype=np.int64)
    real = np.asarray([c.get('score') is not None for c in candidates], dtype=bool)
    return items, real, int(row['target_item'])


def load_dump(path: Path = DUMP, graph: dict | None = None) -> dict:
    if sha256(path) != DUMP_SHA:
        raise ValueError('frozen candidate dump sha256 mismatch')
    graph = load_graph() if graph is None else graph
    n = graph['n_nodes']
    key_to_edge = {int(k): i for i, k in enumerate(graph['edge_keys'])}
    items = np.zeros((0, N_SLOTS), dtype=np.int64)
    real = np.zeros((0, N_SLOTS), dtype=bool)
    target = np.zeros(0, dtype=np.int64)
    query = np.zeros(0, dtype=np.int64)
    edge_idx = np.full((0, N_SLOTS), -1, dtype=np.int32)
    items_l, real_l, target_l, query_l, edge_l = [], [], [], [], []
    with Path(path).open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            it, rmask, tgt = _item_array(row)
            q = int(row['query_item'])
            keys = np.minimum(q, it) * n + np.maximum(q, it)
            idx = np.asarray([key_to_edge.get(int(k), -1) for k in keys], dtype=np.int32)
            idx[~rmask] = -1
            items_l.append(it)
            real_l.append(rmask)
            target_l.append(tgt)
            query_l.append(q)
            edge_l.append(idx)
    items = np.asarray(items_l, dtype=np.int64)
    real = np.asarray(real_l, dtype=bool)
    target = np.asarray(target_l, dtype=np.int64)
    query = np.asarray(query_l, dtype=np.int64)
    edge_idx = np.asarray(edge_l, dtype=np.int32)
    return {
        'items': items, 'real': real, 'target': target, 'query': query,
        'edge_idx': edge_idx, 'n': int(len(target)),
    }


def rerank_hits(items: np.ndarray, real: np.ndarray, edge_idx: np.ndarray,
                target: np.ndarray, edge_values: np.ndarray, *, k: int = K) -> tuple[int, np.ndarray]:
    """Vectorized centered-Borda rerank; returns hits@k and per-row hit mask."""
    n, slots = items.shape
    if real.shape != items.shape or edge_idx.shape != items.shape:
        raise ValueError('candidate arrays disagree')
    ranks = np.arange(slots, dtype=np.float64)[None, :].repeat(n, axis=0)
    edge_mask = (edge_idx >= 0) & real
    safe_idx = np.where(edge_mask, edge_idx, 0)
    prior = np.where(edge_mask, edge_values[safe_idx], 0.0)
    # Primary: descending prior; secondary: ascending item id. Non-edges sort last.
    key = np.where(edge_mask, -prior, np.inf)
    order = np.lexsort((items, key), axis=1)
    m = edge_mask.sum(axis=1)
    pos = np.arange(slots, dtype=np.float64)[None, :]
    centered = pos - (m[:, None].astype(np.float64) - 1.0) / 2.0
    centered = np.where(pos < m[:, None], centered, 0.0)
    borda = np.empty_like(prior, dtype=np.float64)
    np.put_along_axis(borda, order, centered, axis=1)
    final = ranks + borda
    final = np.where(real, final, 1e6 + ranks)
    final_order = np.lexsort((items, ranks, final), axis=1)
    top = np.take_along_axis(items, final_order[:, :k], axis=1)
    hit = (top == target[:, None]).any(axis=1)
    return int(hit.sum()), hit


def baseline_hits(items: np.ndarray, target: np.ndarray, *, k: int = K) -> int:
    return int((items[:, :k] == target[:, None]).any(axis=1).sum())


def permute_within_strata(edge_values: np.ndarray, stratum_ids: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = np.empty_like(edge_values)
    for sid in np.unique(stratum_ids):
        idx = np.flatnonzero(stratum_ids == sid)
        out[idx] = edge_values[idx][rng.permutation(len(idx))]
    return out


def evaluate(seed_values: tuple[int, ...] = SEEDS, permutations: int = PERMUTATIONS) -> dict:
    graph = load_graph()
    data = load_dump(graph=graph)
    base = baseline_hits(data['items'], data['target'])
    observed, hit = rerank_hits(data['items'], data['real'], data['edge_idx'], data['target'], graph['edge_values'])
    control = []
    for seed in seed_values:
        rng = np.random.default_rng(seed)
        for _ in range(permutations):
            values = permute_within_strata(graph['edge_values'], graph['stratum_ids'], rng)
            hits, _ = rerank_hits(data['items'], data['real'], data['edge_idx'], data['target'], values)
            control.append(hits)
    control = np.asarray(control, dtype=np.int64)
    p = (1 + int((control >= observed).sum())) / (1 + len(control))
    margin = observed - int(control.max())
    gates = {
        'observed_gt_2136': bool(observed > BASE_HITS),
        'margin_ge_8': bool(margin >= 8),
        'p_lt_0.05': bool(p < 0.05),
    }
    return {
        'data': data, 'graph': graph, 'baseline': base, 'observed': observed,
        'per_row_hit': hit, 'control': control, 'p': p, 'margin': margin,
        'gates': gates, 'passed': all(gates.values()),
    }
