"""Issue #1197: whole-graph diffusion baseline (no motif reconstruction)."""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
import graphcoord as GC

TARGET_REL = ("results", "research", "issue1197", "full_graph_coords.npz")
TARGET_SCHEMA = "genrec.issue1197.full_graph_coords/1"
TARGET_SHA256 = "6d0ff6a38a4713aac02fb9ffbfeab116cfa571efd669add3d29dfc3cfb14d7b1"
SEED = 42
RANK = 32


def sha256(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_arrays(adjacency, item_ids, *, seed: int = SEED, rank: int = RANK) -> dict:
    item_ids = np.asarray(item_ids, dtype=np.int64)
    n = int(adjacency.shape[0])
    if item_ids.shape != (n,) or not np.array_equal(np.sort(item_ids), np.arange(n, dtype=np.int64)):
        raise ValueError("item ids must be the frozen contiguous 0..N-1 mapping")
    _, g, degree = GC.diffusion_matrix(adjacency)
    valid = degree > 0
    raw = GC.truncated_svd(g, rank=rank, seed=seed).astype(np.float64)
    coords, mu, sd = GC.standardize(raw, valid)
    arrays = {"raw": raw.astype(np.float32), "coords": coords.astype(np.float32),
              "mu": mu.astype(np.float32), "sd": sd.astype(np.float32),
              "valid": valid.astype(np.uint8), "item_ids": item_ids.astype(np.int64)}
    scalars = {"seed": int(seed), "rank": int(rank), "second_order": float(GC.SECOND_ORDER),
               "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
               "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256}
    arrays["content_digest"] = np.asarray(GC._digest_arrays(arrays, scalars))
    return {**arrays, **scalars}


def save_target(arrays: dict, path: Path | str) -> str:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return sha256(path)


def graph_stats(adjacency) -> dict:
    a = adjacency.tocsr().astype(np.float64)
    degree = np.asarray(a.sum(axis=1)).ravel()
    weights = a.data
    return {"nodes": int(a.shape[0]), "edges_undirected": int(a.nnz // 2),
            "nonzero_nodes": int((degree > 0).sum()),
            "weight_min": float(weights.min()) if weights.size else 0.0,
            "weight_max": float(weights.max()) if weights.size else 0.0,
            "weight_mean": float(weights.mean()) if weights.size else 0.0}
