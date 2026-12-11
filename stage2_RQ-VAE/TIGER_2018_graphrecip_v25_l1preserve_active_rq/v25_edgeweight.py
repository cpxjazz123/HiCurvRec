"""Issue #1060: v25 L1-preserving two-scale curvature edge weights.

The mechanism is target-only.  It classifies an edge as *local* when both
endpoints place it in their own top-``k`` incident edges by weight (ties broken
by the smaller neighbour index).  The classification depends only on the frozen
graph, never on a motif name, Stage3 result, L1 label, or a lookup table.

For an undirected edge ``(i, j)``::

    local:      w'_ij = w_ij
    long-range: w'_ij = w_ij * exp(g * tanh(c_i * c_j))

``c`` is the centred squared radius of the node in the frozen Phase 1 manifold
coordinate chart and ``g = 1 / (1 + std(c_valid))``.  No graph curvature,
degree, triangle closure, Jaccard, or behaviour frequency enters ``c`` or ``g``.
``c = 0`` (or ``g = 0``) returns the frozen target bitwise.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

SCHEMA = "genrec.issue1060.v25_l1preserve/1"
RULE_ID = "curvature_gain.v25.l1_preserving_two_scale"
LOCAL_TOP_K = 64
RANK = 32
SEED = 42
SECOND_ORDER = 0.5


def _load_npz(path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {key: np.array(data[key], copy=True) for key in data.files}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def manifold_curvature(frozen) -> tuple[np.ndarray, np.ndarray]:
    """Per-node pure-manifold scalar and valid mask from the frozen target."""
    arrays = _load_npz(frozen) if isinstance(frozen, (str, Path)) else frozen
    coords = np.asarray(arrays["coords"], dtype=np.float64)
    valid = np.asarray(arrays["valid"], dtype=bool)
    if coords.ndim != 2 or valid.shape != (coords.shape[0],) or not valid.any():
        raise ValueError("target coords/valid are not a usable manifold chart")
    x = coords[valid]
    radius = np.linalg.norm(x, axis=1) / np.sqrt(float(x.shape[1]))
    curvature = np.zeros(coords.shape[0], dtype=np.float64)
    curvature[valid] = radius * radius - float(np.median(radius * radius))
    if not np.isfinite(curvature).all():
        raise ValueError("non-finite manifold curvature")
    return curvature, valid


def curvature_gain(curvature, valid=None) -> float:
    """Scale-free gain in ``(0, 1]``; no motif table and no fitted constant."""
    c = np.asarray(curvature, dtype=np.float64)
    if valid is not None:
        c = c[np.asarray(valid, dtype=bool)]
    if c.size == 0 or not np.isfinite(c).all():
        raise ValueError("curvature must be finite and non-empty")
    return float(1.0 / (1.0 + float(np.std(c))))


def kernel_values(c_i, c_j, gain: float) -> np.ndarray:
    """Bounded positive edge multiplier ``exp(g * tanh(c_i*c_j))``."""
    gain = float(gain)
    if not np.isfinite(gain) or gain < 0.0:
        raise ValueError("gain must be finite and non-negative")
    return np.exp(gain * np.tanh(np.asarray(c_i, dtype=np.float64)
                                 * np.asarray(c_j, dtype=np.float64)))


def kernel_torch(c_i, c_j, gain):
    """Torch mirror used by the gradient check; same analytic formula."""
    import torch
    if not bool(torch.isfinite(gain)) or float(gain.detach()) < 0.0:
        raise ValueError("gain must be finite and non-negative")
    return torch.exp(gain * torch.tanh(c_i * c_j))


def local_edge_mask(adjacency, k: int = LOCAL_TOP_K) -> np.ndarray:
    """Symmetric mutual-top-k mask over the matrix's directed edge entries.

    For every row, incident neighbours are ordered by ``(-weight, index)``; the
    first ``k`` are that row's local candidates.  An entry is local only when
    both endpoints select it.  The result has one entry per CSR data slot.
    """
    k = int(k)
    if k <= 0:
        raise ValueError("local top-k must be positive")
    a = sparse.csr_matrix(adjacency).astype(np.float64).copy()
    a.sum_duplicates()
    if a.shape[0] != a.shape[1]:
        raise ValueError("adjacency must be square")
    a = ((a + a.T) * 0.5).tocsr()
    a.setdiag(0.0)
    a.eliminate_zeros()
    selected: set[tuple[int, int]] = set()
    for row in range(a.shape[0]):
        start, end = a.indptr[row], a.indptr[row + 1]
        cols = np.asarray(a.indices[start:end], dtype=np.int64)
        weights = np.asarray(a.data[start:end], dtype=np.float64)
        order = np.lexsort((cols, -weights))[:k]
        selected.update((row, int(cols[pos])) for pos in order)
    rows = np.repeat(np.arange(a.shape[0], dtype=np.int64), np.diff(a.indptr))
    cols = np.asarray(a.indices, dtype=np.int64)
    return np.fromiter(((int(i), int(j)) in selected and (int(j), int(i)) in selected
                        for i, j in zip(rows, cols)),
                       dtype=bool, count=a.nnz)


def _fingerprint(out: sparse.csr_matrix) -> str:
    digest = hashlib.sha256()
    for array in (out.indptr, out.indices, out.data):
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()[:24]


def weighted_adjacency(adjacency, curvature, gain: float, k: int = LOCAL_TOP_K):
    """Apply v25 only to long-range edges and validate the result."""
    a = sparse.csr_matrix(adjacency).astype(np.float64).copy()
    a.sum_duplicates()
    if a.shape[0] != a.shape[1]:
        raise ValueError("adjacency must be square")
    a = ((a + a.T) * 0.5).tocsr()
    a.setdiag(0.0)
    a.eliminate_zeros()
    c = np.asarray(curvature, dtype=np.float64)
    if c.shape != (a.shape[0],) or not np.isfinite(c).all():
        raise ValueError("curvature shape/finite mismatch")
    local = local_edge_mask(a, k)
    if gain == 0.0 or np.all(c == 0.0):
        return a.copy(), np.ones(a.nnz), local, _fingerprint(a)
    rows = np.repeat(np.arange(a.shape[0], dtype=np.int64), np.diff(a.indptr))
    cols = np.asarray(a.indices, dtype=np.int64)
    weights = np.ones(a.nnz, dtype=np.float64)
    weights[~local] = kernel_values(c[rows[~local]], c[cols[~local]], gain)
    out = a.copy()
    out.data = np.asarray(out.data, dtype=np.float64) * weights
    out.setdiag(0.0)
    out.eliminate_zeros()
    out = ((out + out.T) * 0.5).tocsr()
    out.eliminate_zeros()
    if np.any(out.data <= 0.0) or not np.isfinite(out.data).all():
        raise ValueError("invalid v25 weighted adjacency")
    if out.nnz != a.nnz:
        raise ValueError("v25 changed the graph support")
    if (out - out.T).nnz:
        raise ValueError("v25 adjacency is not symmetric")
    return out, weights, local, _fingerprint(out)


def build_v25_target(
    *,
    frozen_path,
    graph,
    base_build,
    target_cls,
    on_target_path,
    seed: int = SEED,
    rank: int = RANK,
    curvatures=None,
    gain: float | None = None,
    zero_target_cls=None,
    weighted_build=None,
    k: int = LOCAL_TOP_K,
):
    """Return ``(target_object, identity)`` for the zero-curvature or v25 branch."""
    frozen = _load_npz(frozen_path)
    if curvatures is None:
        curvature, valid = manifold_curvature(frozen)
    else:
        curvature = np.asarray(curvatures, dtype=np.float64)
        valid = np.asarray(frozen["valid"], dtype=bool)
    if curvature.shape != (len(valid),) or not np.isfinite(curvature).all():
        raise ValueError("curvature shape/finite mismatch")
    gain = curvature_gain(curvature, valid) if gain is None else float(gain)
    frozen_digest = str(np.asarray(frozen["content_digest"]).item())
    if gain == 0.0 or np.all(curvature == 0.0):
        identity = {
            "schema": SCHEMA, "rule_id": RULE_ID + ".zero_curvature",
            "branch": "OFF", "gain": 0.0, "local_top_k": int(k),
            "kernel_active": False, "kernel_weight_all_one": True,
            "kernel_local_all_one": True,
            "kernel_weight_min": 1.0, "kernel_weight_max": 1.0,
            "kernel_weight_mean": 1.0,
            "edge_weight_fingerprint": "identity",
            "frozen_digest": frozen_digest, "target_digest": frozen_digest,
            "target_path": str(frozen_path),
            "curvatures": curvature.tolist(),
            "curvature_mean": float(curvature[valid].mean()),
            "curvature_std": float(curvature[valid].std()),
        }
        return (zero_target_cls or target_cls)(frozen_path), identity
    item_ids = np.asarray(frozen["item_ids"], dtype=np.int64)
    weighted, weights, local, fingerprint = weighted_adjacency(graph, curvature, gain, k)
    factor = weighted.copy()
    factor.data = np.asarray(weights, dtype=np.float64)
    builder = weighted_build or weighted_motif_arrays
    arrays = builder(graph, item_ids, factor, seed=int(seed), rank=int(rank))
    target_digest = str(np.asarray(arrays["content_digest"]).item())
    if target_digest == frozen_digest:
        raise ValueError("v25 ON build did not change the target digest")
    on_target_path = Path(on_target_path)
    on_target_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(on_target_path, **arrays)
    long_weights = weights[~local]
    identity = {
        "schema": SCHEMA, "rule_id": RULE_ID, "branch": "ON",
        "gain": float(gain), "local_top_k": int(k),
        "kernel_active": True, "kernel_weight_all_one": bool(np.all(weights == 1.0)),
        "kernel_local_all_one": bool(np.all(weights[local] == 1.0)),
        "local_edges": int(local.sum()), "long_range_edges": int((~local).sum()),
        "local_share": float(local.mean()),
        "kernel_min": float(long_weights.min()), "kernel_max": float(long_weights.max()),
        "kernel_mean": float(long_weights.mean()),
        "kernel_q25": float(np.quantile(long_weights, 0.25)),
        "kernel_q50": float(np.quantile(long_weights, 0.50)),
        "kernel_q75": float(np.quantile(long_weights, 0.75)),
        "kernel_enhanced_share": float((long_weights > 1.0).mean()) if long_weights.size else 0.0,
        "kernel_damped_share": float((long_weights < 1.0).mean()) if long_weights.size else 0.0,
        "edge_weight_fingerprint": fingerprint,
        "frozen_digest": frozen_digest, "target_digest": target_digest,
        "target_path": str(on_target_path),
        "target_sha256": _sha256(on_target_path),
        "curvatures": curvature.tolist(),
        "curvature_mean": float(curvature[valid].mean()),
        "curvature_std": float(curvature[valid].std()),
        "seed": int(seed), "rank": int(rank), "second_order": SECOND_ORDER,
    }
    return target_cls(on_target_path), identity


def weighted_motif_arrays(graph, item_ids, factor, *, seed: int = SEED,
                          rank: int = RANK) -> dict:
    """Build the frozen reciprocal-motif target with weighted motif edges.

    ``graphrecip.build_arrays`` binarises its input, which would discard the v25
    kernel.  This routine keeps the same motif support and normalisation but
    multiplies each motif edge by ``factor[i, j]`` before the diffusion SVD.
    """
    import graphcoord as GC
    import graphrecip as GM3

    item_ids = np.asarray(item_ids, dtype=np.int64)
    adjacency = sparse.csr_matrix(graph).astype(np.float64)
    n = int(adjacency.shape[0])
    if item_ids.shape != (n,) or not np.array_equal(np.sort(item_ids),
                                                    np.arange(n, dtype=np.int64)):
        raise ValueError("item ids must be the frozen contiguous 0..N-1 mapping")
    a, _, _, _, _ = GM3.motif_matrix(adjacency)
    factor = sparse.csr_matrix(factor).astype(np.float64).tocsr()
    if factor.shape != a.shape:
        raise ValueError("kernel factor shape mismatch")
    a = a.multiply(factor).tocsr()
    a.setdiag(0.0)
    a.eliminate_zeros()
    degree = np.asarray(a.sum(axis=1)).ravel()
    if np.any(degree < 0):
        raise ValueError("negative motif degree")
    inv = np.zeros_like(degree)
    positive = degree > 0
    inv[positive] = 1.0 / np.sqrt(degree[positive])
    scale = sparse.diags(inv, format="csr")
    s = (scale @ a @ scale).tocsr()
    g = (s + float(GM3.SECOND_ORDER) * (s @ s)).tocsr()
    g.setdiag(0.0)
    g.eliminate_zeros()
    valid = degree > 0
    raw = GC.truncated_svd(g, rank=int(rank), seed=int(seed)).astype(np.float64)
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
        "seed": int(seed), "rank": int(rank),
        "second_order": float(GM3.SECOND_ORDER),
        "graph_sha256": GM3.FORWARD_SHA256,
        "train_sha256": GM3.TRAIN_SHA256,
        "items_sha256": GM3.ITEMS_SHA256,
        "metadata_sha256": GM3.METADATA_SHA256,
    }
    arrays["content_digest"] = np.asarray(GC._digest_arrays(arrays, scalars))
    return {**arrays, **scalars}
