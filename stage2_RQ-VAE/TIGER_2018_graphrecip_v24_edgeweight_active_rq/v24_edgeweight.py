"""Issue #1058: v24 pure-manifold curvature modulation of diffusion edge weights.

The mechanism is target-only.  The frozen Phase 1 coordinate target supplies a
per-node manifold curvature proxy; no graph curvature (Forman, Ollivier-Ricci,
degree, triangle closure, Jaccard) enters the formula.  For an undirected edge
``(i, j)``::

    w'_ij = w_ij * K(c_i, c_j, g)
    K = exp(g * tanh(c_i * c_j))

with ``g = 1 / (1 + std(c_valid))``.  ``c`` is the centred squared radius of
the node in the frozen manifold coordinate chart.  Thus ``c = 0`` (or ``g = 0``)
returns the original adjacency exactly, while a non-zero curvature changes only
the edge weights before the frozen zero-diagonal diffusion / rank-32 SVD path.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

SCHEMA = "genrec.issue1058.v24_edgeweight/1"
RULE_ID = "curvature_gain.v24.manifold_edge_weight"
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


def _fingerprint(out: sparse.csr_matrix) -> str:
    digest = hashlib.sha256()
    for array in (out.indptr, out.indices, out.data):
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()[:24]


def weighted_adjacency(adjacency, curvature, gain: float):
    """Apply the v24 kernel to symmetric edge weights and validate the result."""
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
    if gain == 0.0 or np.all(c == 0.0):
        return a.copy(), np.ones(a.nnz), _fingerprint(a)
    rows = np.repeat(np.arange(a.shape[0], dtype=np.int64), np.diff(a.indptr))
    cols = np.asarray(a.indices, dtype=np.int64)
    weights = kernel_values(c[rows], c[cols], gain)
    out = a.copy()
    out.data = np.asarray(out.data, dtype=np.float64) * weights
    out.setdiag(0.0)
    out.eliminate_zeros()
    out = ((out + out.T) * 0.5).tocsr()
    out.eliminate_zeros()
    if (out - out.T).nnz or np.any(out.data <= 0.0) or not np.isfinite(out.data).all():
        raise ValueError("invalid v24 weighted adjacency")
    return out, weights, _fingerprint(out)


def build_v24_target(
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
):
    """Return ``(target_object, identity)`` for the zero-curvature or v24 branch."""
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
            "branch": "OFF", "gain": 0.0, "kernel_active": False,
            "kernel_weight_all_one": True, "kernel_weight_min": 1.0,
            "kernel_weight_max": 1.0, "kernel_weight_mean": 1.0,
            "edge_weight_fingerprint": "identity",
            "frozen_digest": frozen_digest, "target_digest": frozen_digest,
            "target_path": str(frozen_path),
            "curvatures": curvature.tolist(),
            "curvature_mean": float(curvature[valid].mean()),
            "curvature_std": float(curvature[valid].std()),
        }
        return (zero_target_cls or target_cls)(frozen_path), identity
    item_ids = np.asarray(frozen["item_ids"], dtype=np.int64)
    weighted, weights, fingerprint = weighted_adjacency(graph, curvature, gain)
    arrays = base_build(weighted, item_ids, seed=int(seed), rank=int(rank))
    target_digest = str(np.asarray(arrays["content_digest"]).item())
    if target_digest == frozen_digest:
        raise ValueError("v24 ON build did not change the target digest")
    on_target_path = Path(on_target_path)
    on_target_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(on_target_path, **arrays)
    identity = {
        "schema": SCHEMA, "rule_id": RULE_ID, "branch": "ON",
        "gain": float(gain), "kernel_active": True,
        "kernel_weight_all_one": bool(np.all(weights == 1.0)),
        "kernel_min": float(weights.min()), "kernel_max": float(weights.max()),
        "kernel_mean": float(weights.mean()),
        "kernel_q25": float(np.quantile(weights, 0.25)),
        "kernel_q50": float(np.quantile(weights, 0.50)),
        "kernel_q75": float(np.quantile(weights, 0.75)),
        "kernel_enhanced_share": float((weights > 1.0).mean()),
        "kernel_damped_share": float((weights < 1.0).mean()),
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
