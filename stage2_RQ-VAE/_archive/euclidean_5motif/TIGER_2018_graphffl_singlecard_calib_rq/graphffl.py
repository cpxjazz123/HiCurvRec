"""Issue #498: directed feed-forward-loop (FFL) motif diffusion coordinates.

For the frozen directed forward graph ``B`` (unit weights, zero diagonal):

    W_FFL = B . (B^2 + B B^T + B^T B)          (diagonal zero)
    A_FFL = W_FFL + W_FFL^T                    (symmetric motif adjacency)

An edge only survives when it takes part in at least one directed transitive
triangle (``a -> b, b -> c, a -> c``).  Non-transitive directed 3-cycles and
edges without a transitive closure yield zero.  The coordinates are the rank-32
spectral decomposition of ``S + 0.5 S^2`` exactly as in #488/#495/#496.

The target stores the *forward* graph hash; ``FFLTarget`` verifies it instead of
``graphcoord.GraphTarget``, which pins the undirected graph.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

import graphcoord as GC

RANK = 32
SEED = 42
SECOND_ORDER = 0.5
TARGET_REL = ("results", "research", "issue498", "motif_ffl_coords.npz")
TARGET_SCHEMA = "genrec.issue498.motif_ffl_coords/1"
TARGET_SHA256 = "35653c7341109bd0fd29c92e6aa0483aa3bc2d81631f216a6ea415b93bfa8126"
FORWARD_REL = ("assets", "behavior_graph_2018", "forward.npz")
FORWARD_SHA256 = "775f99b72897e3b3045d81b31fc0432f5e936da2aec3b1eb67524ba6267ba0fc"
ITEMS_SHA256 = "d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d"
METADATA_SHA256 = "7b6ccc7f6d78498aad8a269cddfd0b47bcd3467ffd9b211167c4352012c08fa2"
TRAIN_SHA256 = GC.TRAIN_SHA256


def load_forward(path) -> sparse.csr_matrix:
    GC.verify_input(path, FORWARD_SHA256, "forward graph")
    with np.load(path, allow_pickle=False) as data:
        values = np.asarray(data["data"], dtype=np.float64)
        indices = np.asarray(data["indices"], dtype=np.int64)
        indptr = np.asarray(data["indptr"], dtype=np.int64)
        shape = tuple(int(v) for v in data["shape"])
    if len(shape) != 2 or shape[0] != shape[1]:
        raise ValueError("forward graph is not square")
    n = shape[0]
    if indptr.shape != (n + 1,) or int(indptr[-1]) != len(indices) or len(indices) != len(values):
        raise ValueError("forward CSR arrays disagree")
    if np.any(values < 0) or np.any(indices < 0) or np.any(indices >= n):
        raise ValueError("forward graph carries an invalid value/index")
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    graph = sparse.csr_matrix((values, (rows, indices)), shape=(n, n))
    graph.sum_duplicates()
    graph.sort_indices()
    return graph


def binary_forward(graph) -> sparse.csr_matrix:
    b = sparse.csr_matrix(graph).astype(np.float64)
    b.sum_duplicates()
    if b.shape[0] != b.shape[1]:
        raise ValueError("forward graph must be square")
    b.data = np.ones_like(b.data)
    b.setdiag(0.0)
    b.eliminate_zeros()
    return b


def ffl_adjacency(graph) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    b = binary_forward(graph)
    two = (b @ b).tocsr()
    common_out = (b @ b.T).tocsr()
    common_in = (b.T @ b).tocsr()
    w = b.multiply(two + common_out + common_in).tocsr()
    w.setdiag(0.0)
    w.eliminate_zeros()
    a = (w + w.T).tocsr()
    a.setdiag(0.0)
    a.eliminate_zeros()
    return a, w


def motif_matrix(graph):
    a, w = ffl_adjacency(graph)
    degree = np.asarray(a.sum(axis=1)).ravel()
    if np.any(degree < 0):
        raise ValueError("negative motif degree")
    inv = np.zeros_like(degree)
    positive = degree > 0
    inv[positive] = 1.0 / np.sqrt(degree[positive])
    scale = sparse.diags(inv, format="csr")
    s = (scale @ a @ scale).tocsr()
    g = (s + SECOND_ORDER * (s @ s)).tocsr()
    g.setdiag(0.0)
    g.eliminate_zeros()
    return a, w, s, g, degree


def build_arrays(graph, item_ids, *, seed: int = SEED, rank: int = RANK) -> dict:
    item_ids = np.asarray(item_ids, dtype=np.int64)
    n = int(graph.shape[0])
    if item_ids.shape != (n,) or not np.array_equal(np.sort(item_ids), np.arange(n, dtype=np.int64)):
        raise ValueError("item ids must be the frozen contiguous 0..N-1 mapping")
    _, w, _, g, degree = motif_matrix(graph)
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
        "graph_sha256": FORWARD_SHA256, "train_sha256": TRAIN_SHA256,
        "items_sha256": ITEMS_SHA256, "metadata_sha256": METADATA_SHA256,
    }
    arrays["content_digest"] = np.asarray(GC._digest_arrays(arrays, scalars))
    return {**arrays, **scalars}


class FFLTarget:
    """Hash-bound FFL coordinate target (forward-graph identity)."""

    REQUIRED = {"raw", "coords", "mu", "sd", "valid", "item_ids", "content_digest",
                "graph_sha256", "train_sha256", "items_sha256", "metadata_sha256",
                "seed", "rank", "second_order"}

    def __init__(self, path):
        from pathlib import Path
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError("missing FFL coordinate target: " + str(self.path))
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
        expected = {"graph_sha256": FORWARD_SHA256, "train_sha256": TRAIN_SHA256,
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
