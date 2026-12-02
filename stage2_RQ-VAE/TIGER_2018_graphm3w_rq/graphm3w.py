"""Issue #503: triangle + induced open-wedge joint direct-edge diffusion.

For the frozen undirected training graph ``B`` (binary, zero diagonal) with
degrees ``d`` and triangle support ``t = B^2`` on every real edge:

    A_tri(u, v)   = B_uv * t_uv
    A_wedge(u, v) = B_uv * (d_u + d_v - 2 - 2 t_uv)

Both operators live on real edges only (no virtual chords).  Each is degree
normalised separately, so the open-wedge weight scale cannot swamp the triangle
operator, and the joint diffusion operator is their equal-weight sum:

    S_m3w = 0.5 D_tri^{-1/2} A_tri D_tri^{-1/2}
          + 0.5 D_wedge^{-1/2} A_wedge D_wedge^{-1/2}
    G_m3w = S_m3w + 0.5 S_m3w^2                     (diagonal removed)

``K_4`` is carried by the triangle operator alone (wedge vanishes there),
triangle-free cubic graphs by the wedge operator alone (triangle vanishes), and
a dumbbell (two triangles joined by a bridge) mixes both.  Coordinates are the
rank-32 spectral decomposition of ``G_m3w`` exactly as in #488/#495/#498/#501.

The target stores the *undirected* graph hash; ``M3WTarget`` verifies it.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

import graphcoord as GC

RANK = 32
SEED = 42
SECOND_ORDER = 0.5
TRIANGLE_WEIGHT = 0.5
WEDGE_WEIGHT = 0.5
TARGET_REL = ("results", "research", "issue503", "motif_m3w_coords.npz")
TARGET_SCHEMA = "genrec.issue503.motif_m3w_coords/1"
TARGET_SHA256 = "bb69d10b5304de01869148af98be7fb16637a1dbd06ff193c7d2a923039beba4"
GRAPH_REL = ("assets", "behavior_graph_2018", "undirected.npz")
GRAPH_SHA256 = "21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b"
ITEMS_SHA256 = "d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d"
METADATA_SHA256 = "7b6ccc7f6d78498aad8a269cddfd0b47bcd3467ffd9b211167c4352012c08fa2"
TRAIN_SHA256 = GC.TRAIN_SHA256


def load_undirected(path) -> sparse.csr_matrix:
    GC.verify_input(path, GRAPH_SHA256, "undirected graph")
    with np.load(path, allow_pickle=False) as data:
        values = np.asarray(data["data"], dtype=np.float64)
        indices = np.asarray(data["indices"], dtype=np.int64)
        indptr = np.asarray(data["indptr"], dtype=np.int64)
        shape = tuple(int(v) for v in data["shape"])
    if len(shape) != 2 or shape[0] != shape[1]:
        raise ValueError("undirected graph is not square")
    n = shape[0]
    if indptr.shape != (n + 1,) or int(indptr[-1]) != len(indices) or len(indices) != len(values):
        raise ValueError("undirected CSR arrays disagree")
    if np.any(values < 0) or np.any(indices < 0) or np.any(indices >= n):
        raise ValueError("undirected graph carries an invalid value/index")
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    graph = sparse.csr_matrix((values, (rows, indices)), shape=(n, n))
    graph.sum_duplicates()
    graph.sort_indices()
    return graph


def binary_undirected(graph) -> sparse.csr_matrix:
    b = sparse.csr_matrix(graph).astype(np.float64)
    b.sum_duplicates()
    if b.shape[0] != b.shape[1]:
        raise ValueError("undirected graph must be square")
    b.data = np.ones_like(b.data)
    if (b - b.T).nnz != 0:
        raise ValueError("undirected graph is not symmetric")
    b.setdiag(0.0)
    b.eliminate_zeros()
    return b


def _edge_matrix(b, weight) -> sparse.csr_matrix:
    rows = np.repeat(np.arange(b.shape[0], dtype=np.int64), np.diff(b.indptr))
    cols = b.indices
    a = sparse.csr_matrix((weight, (rows, cols)), shape=b.shape)
    a.sum_duplicates()
    a.setdiag(0.0)
    a.eliminate_zeros()
    if (a - a.T).nnz != 0:
        raise ValueError("motif adjacency is not symmetric")
    return a


def triangle_adjacency(graph) -> sparse.csr_matrix:
    """``A_tri(u, v) = B_uv t_uv`` on every real edge."""
    b = binary_undirected(graph)
    support = (b @ b).tocsr()
    rows = np.repeat(np.arange(b.shape[0], dtype=np.int64), np.diff(b.indptr))
    weight = np.asarray(support[rows, b.indices]).ravel()
    return _edge_matrix(b, weight)


def wedge_adjacency(graph) -> sparse.csr_matrix:
    """``A_uv = B_uv (d_u + d_v - 2 - 2 t_uv)`` on every real edge."""
    b = binary_undirected(graph)
    degree = np.asarray(b.sum(axis=1)).ravel()
    support = (b @ b).tocsr()
    rows = np.repeat(np.arange(b.shape[0], dtype=np.int64), np.diff(b.indptr))
    cols = b.indices
    tri = np.asarray(support[rows, cols]).ravel()
    weight = degree[rows] + degree[cols] - 2.0 - 2.0 * tri
    if np.any(weight < 0):
        raise ValueError("negative open-wedge weight")
    return _edge_matrix(b, weight)


def _normalise(a: sparse.csr_matrix):
    degree = np.asarray(a.sum(axis=1)).ravel()
    inv = np.zeros_like(degree)
    positive = degree > 0
    inv[positive] = 1.0 / np.sqrt(degree[positive])
    scale = sparse.diags(inv, format="csr")
    return (scale @ a @ scale).tocsr(), degree


def motif_matrix(graph):
    s_tri, d_tri = _normalise(triangle_adjacency(graph))
    s_wed, d_wed = _normalise(wedge_adjacency(graph))
    s = (TRIANGLE_WEIGHT * s_tri + WEDGE_WEIGHT * s_wed).tocsr()
    g = (s + SECOND_ORDER * (s @ s)).tocsr()
    g.setdiag(0.0)
    g.eliminate_zeros()
    degree = d_tri + d_wed
    return s, s_tri, s_wed, g, degree


def build_arrays(graph, item_ids, *, seed: int = SEED, rank: int = RANK) -> dict:
    item_ids = np.asarray(item_ids, dtype=np.int64)
    n = int(graph.shape[0])
    if item_ids.shape != (n,) or not np.array_equal(np.sort(item_ids), np.arange(n, dtype=np.int64)):
        raise ValueError("item ids must be the frozen contiguous 0..N-1 mapping")
    _, _, _, g, degree = motif_matrix(graph)
    valid = degree > 0
    raw = GC.truncated_svd(g, rank=rank, seed=seed).astype(np.float64)
    coords, mu, sd = GC.standardize(raw, valid)
    arrays = {
        "raw": raw.astype(np.float32),
        "coords": coords.astype(np.float32),
        "mu": mu.astype(np.float32),
        "sd": sd.astype(np.float32),
        "valid": valid.astype(np.uint8),
        "item_ids": item_ids.astype(np.int64),
    }
    scalars = {
        "seed": int(seed), "rank": int(rank), "second_order": float(SECOND_ORDER),
        "graph_sha256": GRAPH_SHA256, "train_sha256": TRAIN_SHA256,
        "items_sha256": ITEMS_SHA256, "metadata_sha256": METADATA_SHA256,
    }
    arrays["content_digest"] = np.asarray(GC._digest_arrays(arrays, scalars))
    return {**arrays, **scalars}


class M3WTarget:
    """Hash-bound joint triangle+wedge coordinate target (undirected identity)."""

    REQUIRED = {"raw", "coords", "mu", "sd", "valid", "item_ids", "content_digest",
                "graph_sha256", "train_sha256", "items_sha256", "metadata_sha256",
                "seed", "rank", "second_order"}

    def __init__(self, path):
        from pathlib import Path
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError("missing joint motif coordinate target: " + str(self.path))
        with np.load(self.path, allow_pickle=False) as data:
            missing = self.REQUIRED.difference(data.files)
            if missing:
                raise ValueError("target lacks " + ", ".join(sorted(missing)))
            self.raw = np.asarray(data["raw"], dtype=np.float32)
            self.coords = np.asarray(data["coords"], dtype=np.float32)
            self.mu = np.asarray(data["mu"], dtype=np.float32)
            self.sd = np.asarray(data["sd"], dtype=np.float32)
            self.valid = np.asarray(data["valid"], dtype=bool)
            self.item_ids = np.asarray(data["item_ids"], dtype=np.int64)
            self.digest = str(data["content_digest"].item())
            hashes = {key: str(data[key].item()) for key in
                      ("graph_sha256", "train_sha256", "items_sha256", "metadata_sha256")}
            self.seed = int(data["seed"].item())
            self.rank = int(data["rank"].item())
            self.second_order = float(data["second_order"].item())
        if self.raw.ndim != 2 or self.coords.shape != self.raw.shape:
            raise ValueError("target coordinate shape mismatch")
        if self.mu.shape != (self.raw.shape[1],) or self.sd.shape != (self.raw.shape[1],):
            raise ValueError("target statistics shape mismatch")
        if self.valid.shape != (self.raw.shape[0],) or self.item_ids.shape != (self.raw.shape[0],):
            raise ValueError("target mask/item mapping shape mismatch")
        if self.mu.shape[0] != RANK:
            raise ValueError("target rank disagrees with the frozen contract")
        expected = {"graph_sha256": GRAPH_SHA256, "train_sha256": TRAIN_SHA256,
                    "items_sha256": ITEMS_SHA256, "metadata_sha256": METADATA_SHA256}
        if hashes != expected:
            raise ValueError("target input hashes disagree with the frozen identities")
        arrays = {"raw": self.raw, "coords": self.coords, "mu": self.mu, "sd": self.sd,
                  "valid": self.valid.astype(np.uint8), "item_ids": self.item_ids}
        scalars = {"seed": self.seed, "rank": self.rank, "second_order": self.second_order,
                   **hashes}
        if GC._digest_arrays(arrays, scalars) != self.digest:
            raise ValueError("target content digest mismatch")
        if self.valid.any():
            expected_coords = (self.raw[self.valid] - self.mu) / self.sd
            if not np.allclose(self.coords[self.valid], expected_coords, atol=1e-5, rtol=0.0):
                raise ValueError("target rows are not recomputable from raw/mu/sd")
        if np.any(self.coords[~self.valid] != 0.0):
            raise ValueError("masked rows must carry zero coordinates")

    @property
    def coverage(self) -> float:
        return float(self.valid.mean())

    def tensors(self, device):
        import torch
        return (torch.from_numpy(self.coords).to(device),
                torch.from_numpy(self.valid).to(device))
