"""Issue #489: dual-motif hierarchical spectral coordinates.

Two positional targets are distilled into two different quantization depths:

* ``L1`` reads the 16-d spectral coordinate of the triangle-motif adjacency
  ``A_tri = A^2 . A`` (coarse closed communities);
* ``L2`` reads the 16-d spectral coordinate of the *de-chorded* 4-ring parallel
  replacement motif: two-hop common-neighbour counts ``C = A^2`` with direct
  edges removed, each row trimmed to its 50 strongest pairs, symmetrised with the
  row maximum and restricted to ``C >= 2`` (a chordless 4-ring exists).

``L1`` is regressed from the public L1 STE vector ``q1`` and ``L2`` from the
cumulative ``q1 + q2`` STE vector, so codebooks only follow the quantisation
loss.  Nodes without a motif edge are masked per target.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy import sparse

import graphcoord as GC

RANK = 16
SEED = 42
SECOND_ORDER = 0.5
TOPK = 50
MIN_COMMON = 2
WEIGHT_MAX = 0.01
TARGET_REL = ("results", "research", "issue489", "hier_motif_coords.npz")
TARGET_SCHEMA = "genrec.issue489.hier_motif_coords/1"
TARGET_SHA256 = "391ba9bf7773c16599f953d7a7a0ce309d060f2aa96ba188d6b51cf9d6ee7b1a"


def binary_adjacency(adjacency) -> sparse.csr_matrix:
    a = sparse.csr_matrix(adjacency).astype(np.float64)
    a.sum_duplicates()
    if a.shape[0] != a.shape[1]:
        raise ValueError("adjacency must be square")
    if (a - a.T).nnz != 0:
        raise ValueError("adjacency must be symmetric")
    a.data = np.ones_like(a.data)
    a.setdiag(0.0)
    a.eliminate_zeros()
    return a


def triangle_adjacency(adjacency) -> sparse.csr_matrix:
    a = binary_adjacency(adjacency)
    tri = ((a @ a).multiply(a)).tocsr()
    tri.setdiag(0.0)
    tri.eliminate_zeros()
    return tri


def square_motif_adjacency(adjacency, *, topk: int = TOPK,
                           min_common: int = MIN_COMMON) -> sparse.csr_matrix:
    """De-chorded 4-ring parallel-replacement motif adjacency."""
    a = binary_adjacency(adjacency)
    common = (a @ a).tocsr()
    # Remove the direct edges (and the diagonal) from the two-hop counts.
    common = common - common.multiply(a)
    common.setdiag(0.0)
    common.eliminate_zeros()
    n = a.shape[0]
    rows, cols, vals = [], [], []
    for u in range(n):
        start, end = common.indptr[u], common.indptr[u + 1]
        index = common.indices[start:end]
        value = common.data[start:end]
        keep = value >= float(min_common)
        index, value = index[keep], value[keep]
        if value.size > topk:
            order = np.lexsort((index, -value))[:topk]
            index, value = index[order], value[order]
        rows.append(np.full(index.size, u, dtype=np.int64))
        cols.append(index.astype(np.int64))
        vals.append(value.astype(np.float64))
    rows = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
    cols = np.concatenate(cols) if cols else np.zeros(0, dtype=np.int64)
    vals = np.concatenate(vals) if vals else np.zeros(0, dtype=np.float64)
    motif = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))
    motif = motif.maximum(motif.T).tocsr()
    motif.setdiag(0.0)
    motif.eliminate_zeros()
    return motif


def _spectral(adjacency, *, rank: int = RANK, seed: int = SEED):
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    inv = np.zeros_like(degree)
    positive = degree > 0
    inv[positive] = 1.0 / np.sqrt(degree[positive])
    scale = sparse.diags(inv, format="csr")
    s = (scale @ adjacency @ scale).tocsr()
    g = (s + SECOND_ORDER * (s @ s)).tocsr()
    g.setdiag(0.0)
    g.eliminate_zeros()
    valid = degree > 0
    raw = GC.truncated_svd(g, rank=rank, seed=seed).astype(np.float64)
    coords, mu, sd = GC.standardize(raw, valid)
    return raw, coords, mu, sd, valid, degree


def build_arrays(adjacency, item_ids, *, seed: int = SEED, rank: int = RANK) -> dict:
    item_ids = np.asarray(item_ids, dtype=np.int64)
    n = int(adjacency.shape[0])
    if item_ids.shape != (n,) or not np.array_equal(np.sort(item_ids), np.arange(n, dtype=np.int64)):
        raise ValueError("item ids must be the frozen contiguous 0..N-1 mapping")
    tri = triangle_adjacency(adjacency)
    sq = square_motif_adjacency(adjacency)
    tri_raw, tri_coords, tri_mu, tri_sd, tri_valid, tri_degree = _spectral(tri, rank=rank, seed=seed)
    sq_raw, sq_coords, sq_mu, sq_sd, sq_valid, sq_degree = _spectral(sq, rank=rank, seed=seed)
    arrays = {
        "tri_raw": tri_raw.astype(np.float32),
        "tri_coords": tri_coords.astype(np.float32),
        "tri_mu": tri_mu.astype(np.float32),
        "tri_sd": tri_sd.astype(np.float32),
        "tri_valid": tri_valid.astype(np.uint8),
        "tri_degree": tri_degree.astype(np.int64),
        "sq_raw": sq_raw.astype(np.float32),
        "sq_coords": sq_coords.astype(np.float32),
        "sq_mu": sq_mu.astype(np.float32),
        "sq_sd": sq_sd.astype(np.float32),
        "sq_valid": sq_valid.astype(np.uint8),
        "sq_degree": sq_degree.astype(np.int64),
        "item_ids": item_ids.astype(np.int64),
    }
    scalars = {
        "seed": int(seed), "rank": int(rank), "second_order": float(SECOND_ORDER),
        "topk": int(TOPK), "min_common": int(MIN_COMMON),
        "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
        "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256,
    }
    arrays["content_digest"] = np.asarray(_digest_arrays(arrays, scalars))
    return {**arrays, **scalars}


def _digest_arrays(arrays: dict[str, np.ndarray], scalars: dict[str, object]) -> str:
    digest = hashlib.sha256()
    for key in ("tri_raw", "tri_coords", "tri_mu", "tri_sd", "tri_valid", "tri_degree",
                "sq_raw", "sq_coords", "sq_mu", "sq_sd", "sq_valid", "sq_degree", "item_ids"):
        array = np.ascontiguousarray(np.asarray(arrays[key]))
        digest.update(key.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    for key in sorted(scalars):
        digest.update(key.encode())
        digest.update(str(scalars[key]).encode())
    return digest.hexdigest()


class HierTarget:
    """Hash-bound dual target verified row by row at load time."""

    REQUIRED = {"tri_raw", "tri_coords", "tri_mu", "tri_sd", "tri_valid", "tri_degree",
                "sq_raw", "sq_coords", "sq_mu", "sq_sd", "sq_valid", "sq_degree",
                "item_ids", "content_digest", "graph_sha256", "train_sha256",
                "items_sha256", "metadata_sha256", "seed", "rank", "second_order",
                "topk", "min_common"}

    def __init__(self, path: Path | str):
        self.path = Path(path)
        with np.load(self.path, allow_pickle=False) as data:
            missing = self.REQUIRED.difference(data.files)
            if missing:
                raise ValueError("target lacks " + ", ".join(sorted(missing)))
            self.tri_raw = np.asarray(data["tri_raw"], dtype=np.float32)
            self.tri_coords = np.asarray(data["tri_coords"], dtype=np.float32)
            self.tri_mu = np.asarray(data["tri_mu"], dtype=np.float32)
            self.tri_sd = np.asarray(data["tri_sd"], dtype=np.float32)
            self.tri_valid = np.asarray(data["tri_valid"], dtype=bool)
            self.sq_raw = np.asarray(data["sq_raw"], dtype=np.float32)
            self.sq_coords = np.asarray(data["sq_coords"], dtype=np.float32)
            self.sq_mu = np.asarray(data["sq_mu"], dtype=np.float32)
            self.sq_sd = np.asarray(data["sq_sd"], dtype=np.float32)
            self.sq_valid = np.asarray(data["sq_valid"], dtype=bool)
            self.item_ids = np.asarray(data["item_ids"], dtype=np.int64)
            self.digest = str(data["content_digest"].item())
            hashes = {key: str(data[key].item()) for key in
                      ("graph_sha256", "train_sha256", "items_sha256", "metadata_sha256")}
            self.seed = int(data["seed"].item())
            self.rank = int(data["rank"].item())
            self.second_order = float(data["second_order"].item())
            self.topk = int(data["topk"].item())
            self.min_common = int(data["min_common"].item())
        expected = {"graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
                    "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256}
        if hashes != expected:
            raise ValueError("target input hashes disagree with the frozen identities")
        for group in ("tri", "sq"):
            raw = getattr(self, group + "_raw")
            coords = getattr(self, group + "_coords")
            valid = getattr(self, group + "_valid")
            mu = getattr(self, group + "_mu")
            sd = getattr(self, group + "_sd")
            if raw.ndim != 2 or coords.shape != raw.shape or mu.shape != (raw.shape[1],) \
                    or sd.shape != (raw.shape[1],) or valid.shape != (raw.shape[0],):
                raise ValueError(group + " target shapes disagree")
            if np.any(sd <= 0) or not np.isfinite(sd).all():
                raise ValueError(group + " target has invalid column scale")
            if np.any(coords[~valid] != 0.0):
                raise ValueError(group + " masked rows must carry zero coordinates")
            if valid.any() and not np.allclose(coords[valid], (raw[valid] - mu) / sd,
                                               atol=1e-5, rtol=0.0):
                raise ValueError(group + " rows are not recomputable from raw/mu/sd")
        digest = self._digest()
        if digest != self.digest:
            raise ValueError("target content digest mismatch")

    def _digest(self) -> str:
        with np.load(self.path, allow_pickle=False) as data:
            arrays = {key: np.asarray(data[key]) for key in
                      ("tri_raw", "tri_coords", "tri_mu", "tri_sd", "tri_valid", "tri_degree",
                       "sq_raw", "sq_coords", "sq_mu", "sq_sd", "sq_valid", "sq_degree", "item_ids")}
            scalars = {"seed": self.seed, "rank": self.rank,
                       "second_order": self.second_order, "topk": self.topk,
                       "min_common": self.min_common,
                       "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
                       "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256}
        return _digest_arrays(arrays, scalars)

    def tensors(self, device):
        import torch
        return {
            "tri": (torch.from_numpy(self.tri_coords).to(device),
                    torch.from_numpy(self.tri_valid).to(device)),
            "sq": (torch.from_numpy(self.sq_coords).to(device),
                   torch.from_numpy(self.sq_valid).to(device)),
        }
