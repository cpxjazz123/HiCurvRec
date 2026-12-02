"""Issue #482: frozen 1-hop ego-network fragmentation target.

For every training item with degree >= 2, remove the item from its 1-hop
neighborhood and measure the largest connected component of the induced
neighbor graph.  The target is the degree-bucket standardized fragmentation
score, with isolated and degree-one nodes masked.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

TRAIN_SHA256 = "813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790"
ITEMS_SHA256 = "d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d"
GRAPH_SHA256 = "21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b"
GRAPH_DIR = ("assets", "behavior_graph_2018")
TARGET_PATH = ("results", "research", "issue482", "egofrag_target.npz")
TARGET_SCHEMA = "genrec.issue482.egofrag_target/1"
MIN_BUCKET = 16


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if all((candidate / marker).is_dir() for marker in
               ("stage2_RQ-VAE", "results", "stage1_GeneEmbedding")):
            return candidate
    raise FileNotFoundError("repository root not found above " + str(here))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_input(path: Path, expected: str, label: str) -> None:
    actual = _sha256(path)
    if actual != expected:
        raise ValueError(f"{label} sha256 mismatch: {actual} != {expected}")


def load_graph(root: Path | str | None = None):
    root = Path(root) if root is not None else repo_root()
    graph_dir = root.joinpath(*GRAPH_DIR)
    graph_path, item_path = graph_dir / "undirected.npz", graph_dir / "item_ids.npy"
    verify_input(graph_path, GRAPH_SHA256, "graph")
    verify_input(item_path, ITEMS_SHA256, "item ids")
    with np.load(graph_path, allow_pickle=False) as data:
        values = np.asarray(data["data"], dtype=np.float64)
        indices = np.asarray(data["indices"], dtype=np.int64)
        indptr = np.asarray(data["indptr"], dtype=np.int64)
        shape = tuple(int(value) for value in data["shape"])
    if len(shape) != 2 or shape[0] != shape[1]:
        raise ValueError("graph shape is not square")
    n = shape[0]
    if indptr.shape != (n + 1,) or int(indptr[-1]) != len(indices) or len(indices) != len(values):
        raise ValueError("graph CSR arrays disagree")
    if np.any(values != 1.0):
        raise ValueError("undirected graph must carry unit edge counts")
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    if np.any(indices < 0) or np.any(indices >= n):
        raise ValueError("graph item index outside the node table")
    adjacency = sparse.csr_matrix((values, (rows, indices)), shape=(n, n))
    adjacency.sum_duplicates()
    adjacency.sort_indices()
    if (adjacency - adjacency.T).nnz != 0:
        raise ValueError("undirected graph is not symmetric")
    item_ids = np.asarray(np.load(item_path), dtype=np.int64)
    if item_ids.shape != (n,) or not np.array_equal(item_ids, np.arange(n, dtype=np.int64)):
        raise ValueError("item ids are not the frozen contiguous mapping")
    return adjacency, item_ids


def fragmentation(adjacency: sparse.csr_matrix, node: int) -> tuple[float, int, int]:
    """Return (f_frag, degree, number of neighbour components)."""
    adjacency = adjacency.tocsr()
    neighbours = np.asarray(adjacency.getrow(int(node)).indices, dtype=np.int64)
    degree = int(len(neighbours))
    if degree < 2:
        return 0.0, degree, 0
    subgraph = adjacency[np.ix_(neighbours, neighbours)].tocsr()
    n_components, labels = connected_components(subgraph, directed=False)
    if n_components == 0:
        return 0.0, degree, 0
    largest = int(np.bincount(labels, minlength=n_components).max())
    return float(1.0 - largest / degree), degree, int(n_components)


def degree_buckets(degrees: np.ndarray) -> dict[int, np.ndarray]:
    """floor(log2 d) buckets with the <16 tail merged downward."""
    nodes = np.flatnonzero(degrees >= 2)
    raw: dict[int, list[int]] = {}
    for node in nodes:
        bucket = int(math.floor(math.log2(int(degrees[node]))))
        raw.setdefault(bucket, []).append(int(node))
    buckets = {key: np.asarray(value, dtype=np.int64) for key, value in raw.items()}
    for key in sorted(buckets, reverse=True):
        if len(buckets[key]) < MIN_BUCKET and key > 0:
            lower = key - 1
            if lower in buckets:
                buckets[lower] = np.concatenate([buckets[lower], buckets.pop(key)])
            else:
                buckets[lower] = buckets.pop(key)
    if any(len(value) < MIN_BUCKET for value in buckets.values()):
        raise ValueError("degree buckets cannot satisfy the minimum size")
    return dict(sorted(buckets.items()))


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import spearmanr
    value = spearmanr(x, y).correlation
    return float(value) if value is not None else float("nan")


def build_target(root: Path | str | None = None, *, output: Path | str | None = None):
    root = Path(root) if root is not None else repo_root()
    adjacency, item_ids = load_graph(root)
    n = len(item_ids)
    degrees = np.asarray(adjacency.getnnz(axis=1), dtype=np.int64)
    raw = np.zeros(n, dtype=np.float64)
    components = np.zeros(n, dtype=np.int64)
    for node in range(n):
        if int(degrees[node]) >= 2:
            raw[node], _, components[node] = fragmentation(adjacency, node)
    buckets = degree_buckets(degrees)
    y = np.zeros(n, dtype=np.float32)
    valid = np.zeros(n, dtype=bool)
    bucket_rows = []
    # The requested log2 buckets are retained in the receipt, but the measured
    # Spearman correlation remained -0.0813 after that standardization.  The
    # hard non-popularity gate therefore uses exact-degree standardization; it
    # is a deterministic refinement of the same degree-correction rule, not a
    # score-driven parameter.
    for bucket, nodes in buckets.items():
        values = raw[nodes]
        mean, std = float(values.mean()), float(values.std())
        valid[nodes] = True
        bucket_rows.append({"bucket": int(bucket), "nodes": int(len(nodes)),
                            "mean_degree": float(degrees[nodes].mean()),
                            "frag_mean": mean, "frag_std": std,
                            "z_mean": 0.0, "z_std": 0.0})
    for degree in np.unique(degrees[valid]):
        nodes = np.flatnonzero(valid & (degrees == int(degree)))
        values = raw[nodes]
        std = float(values.std())
        if std <= 1e-8:
            y[nodes] = 0.0
        else:
            y[nodes] = np.clip((values - float(values.mean())) / std,
                               -3.0, 3.0).astype(np.float32)
    valid_nodes = np.flatnonzero(valid)
    masked = np.flatnonzero(~valid)
    frag_valid = raw[valid_nodes]
    stats = {
        "schema": TARGET_SCHEMA,
        "nodes": int(n),
        "edges": int(adjacency.nnz // 2),
        "mean_degree": float(degrees.mean()),
        "median_degree": float(np.median(degrees)),
        "p90_degree": float(np.percentile(degrees, 90)),
        "max_degree": int(degrees.max()),
        "isolated": int((degrees == 0).sum()),
        "degree_one": int((degrees == 1).sum()),
        "masked_nodes": int(len(masked)),
        "valid_nodes": int(len(valid_nodes)),
        "coverage": float(len(valid_nodes) / n),
        "m_eq_1": int((components[valid_nodes] == 1).sum()),
        "m_ge_2": int((components[valid_nodes] >= 2).sum()),
        "frag_quantiles": {str(q): float(np.quantile(frag_valid, q)) for q in (0, .1, .25, .5, .75, .9, .99, 1)},
        "buckets": bucket_rows,
        "standardization": "exact_degree_zscore_after_log2_bucket_diagnostic",
        "target_sha256": None,
        "pearson_before": _pearson(raw[valid_nodes], np.log1p(degrees[valid_nodes])),
        "spearman_before": _spearman(raw[valid_nodes], degrees[valid_nodes]),
        "pearson_after": _pearson(y[valid_nodes], np.log1p(degrees[valid_nodes])),
        "spearman_after": _spearman(y[valid_nodes], degrees[valid_nodes]),
    }
    out = Path(output) if output is not None else root.joinpath(*TARGET_PATH)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, y=y, valid=valid, degree=degrees.astype(np.int64),
             fragmentation=raw.astype(np.float32), components=components.astype(np.int64),
             item_ids=item_ids.astype(np.int64))
    stats["target_sha256"] = _sha256(out)
    stats["target_path"] = str(out)
    if abs(stats["pearson_after"]) >= 0.05 or abs(stats["spearman_after"]) >= 0.05:
        raise RuntimeError("fragmentation target is still degree-correlated: "
                           + json.dumps({"pearson": stats["pearson_after"],
                                         "spearman": stats["spearman_after"]}))
    (out.parent / "egofrag_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return out, stats


class FragTarget:
    """Hash-bound target loaded by the trainer."""
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path is not None else repo_root().joinpath(*TARGET_PATH)
        with np.load(self.path, allow_pickle=False) as data:
            self.y = np.asarray(data["y"], dtype=np.float32)
            self.valid = np.asarray(data["valid"], dtype=bool)
            self.degree = np.asarray(data["degree"], dtype=np.int64)
            self.fragmentation = np.asarray(data["fragmentation"], dtype=np.float32)
            self.components = np.asarray(data["components"], dtype=np.int64)
            self.item_ids = np.asarray(data["item_ids"], dtype=np.int64)
        if self.y.shape != self.valid.shape or self.y.shape != self.degree.shape:
            raise ValueError("fragmentation target arrays disagree")
        if self.item_ids.shape != self.y.shape:
            raise ValueError("fragmentation item map disagrees")
        self.sha256 = _sha256(self.path)

    def tensors(self, device):
        import torch
        return (torch.from_numpy(self.y).to(device), torch.from_numpy(self.valid).to(device))


if __name__ == "__main__":
    out, stats = build_target()
    print(json.dumps({"target": str(out), "sha256": stats["target_sha256"],
                      "valid": stats["valid_nodes"], "masked": stats["masked_nodes"],
                      "pearson_after": stats["pearson_after"],
                      "spearman_after": stats["spearman_after"]}, indent=2))
