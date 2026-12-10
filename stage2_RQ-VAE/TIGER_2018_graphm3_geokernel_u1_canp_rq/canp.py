"""Issue #1035 U1: Curvature-Aligned Node Potential (CANP) kernel.

A rank-1 node-potential kernel built from the existing manifold calibration:

    u_{i,k} = ||raw_i[k*8:(k+1)*8]||_2 / block_scales[k]
    d       = c / (||c||_2 + EPS)
    s_i     = sum_k d_k u_{i,k}
    z_i     = clip((s_i - median(s_valid)) / ((Q75-Q25)/1.349 + EPS), -Z, Z)
    kappa   = ||c||_2 / (||c||_2 + C0)
    p_i     = exp(kappa * gamma * z_i)
    K_ij    = p_i p_j,   A' = D_p A D_p

The five candidate copies share this file byte-for-byte and use the same constants.
No per-candidate name, no branch, no legacy-kernel constant, no graph-curvature derivation.
Zero curvature (or gamma = 0) calls the frozen Euclidean builder directly.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

import graphcoord as GC

C0 = 1.0
GAMMA = 0.35
Z = 2.5
EPS = 1e-12
BLOCKS = 4
BLOCK_WIDTH = 8
RANK = 32
SEED = 42


def block_norms(raw: np.ndarray, block_scales: np.ndarray) -> np.ndarray:
    """u_{i,k} = ||raw_i[k*8:(k+1)*8]||_2 / block_scales[k] (>= 0)."""
    raw = np.asarray(raw, dtype=np.float64)
    scales = np.asarray(block_scales, dtype=np.float64).reshape(-1)
    if raw.ndim != 2 or raw.shape[1] != BLOCKS * BLOCK_WIDTH:
        raise ValueError("raw must have 4*8 columns")
    if scales.shape != (BLOCKS,) or np.any(scales <= 0):
        raise ValueError("block_scales must be four positive values")
    blocks = raw.reshape(raw.shape[0], BLOCKS, BLOCK_WIDTH)
    return np.linalg.norm(blocks, axis=2) / scales[None, :]


def curvature_direction(curvatures: np.ndarray) -> np.ndarray:
    c = np.asarray(curvatures, dtype=np.float64).reshape(-1)
    if c.shape != (BLOCKS,) or not np.isfinite(c).all():
        raise ValueError("curvatures must be four finite values")
    return c / (float(np.linalg.norm(c)) + EPS)


def curvature_score(raw: np.ndarray, curvatures: np.ndarray,
                    block_scales: np.ndarray) -> np.ndarray:
    return block_norms(raw, block_scales) @ curvature_direction(curvatures)


def robust_z(score: np.ndarray, valid: np.ndarray) -> np.ndarray:
    score = np.asarray(score, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if score.shape != valid.shape:
        raise ValueError("score/valid shape mismatch")
    z = np.zeros_like(score)
    if not valid.any():
        return z
    values = score[valid]
    median = float(np.median(values))
    q75, q25 = np.quantile(values, 0.75), np.quantile(values, 0.25)
    scale = float((q75 - q25) / 1.349)
    z[valid] = np.clip((values - median) / (scale + EPS), -Z, Z)
    return z


def kappa(curvatures: np.ndarray) -> float:
    norm = float(np.linalg.norm(np.asarray(curvatures, dtype=np.float64)))
    return norm / (norm + C0)


def potentials(curvatures: np.ndarray, score: np.ndarray, valid: np.ndarray,
               gamma: float = GAMMA) -> np.ndarray:
    """p_i = exp(kappa * gamma * z_i); p_i = 1 where z_i = 0."""
    z = robust_z(score, valid)
    return np.exp(kappa(curvatures) * float(gamma) * z)


def is_degenerate(curvatures: np.ndarray, gamma: float = GAMMA) -> bool:
    return float(np.abs(np.asarray(curvatures, dtype=np.float64)).sum()) == 0.0 or float(gamma) == 0.0


def weighted_adjacency(adjacency, potentials_: np.ndarray):
    """A' = D_p A D_p with an explicit zero diagonal and exact symmetry."""
    a = adjacency if sparse.issparse(adjacency) else sparse.csr_matrix(np.asarray(adjacency))
    a = a.tocsr().astype(np.float64)
    p = np.asarray(potentials_, dtype=np.float64)
    if a.shape[0] != a.shape[1] or p.shape != (a.shape[0],):
        raise ValueError("adjacency/potential shape mismatch")
    if not np.isfinite(p).all() or np.any(p <= 0):
        raise ValueError("potentials must be finite and positive")
    scaled = sparse.diags(p, format="csr") @ a @ sparse.diags(p, format="csr")
    scaled = scaled.tocsr()
    diag = np.asarray(scaled.diagonal())
    if np.any(diag != 0.0):
        scaled = (scaled - sparse.diags(diag, format="csr")).tocsr()
    scaled = ((scaled + scaled.T) * 0.5).tocsr()
    scaled.eliminate_zeros()
    if np.any(np.asarray(scaled.diagonal()) != 0.0):
        raise RuntimeError("CANP adjacency diagonal failed to zero")
    if np.any(scaled.data <= 0):
        raise ValueError("CANP adjacency has non-positive weights")
    return scaled


def normalised_operator(operator_adjacency):
    """S = D^-1/2 A D^-1/2 and G = S + 0.5 S^2 with the diagonal removed."""
    a = operator_adjacency if sparse.issparse(operator_adjacency) else sparse.csr_matrix(np.asarray(operator_adjacency))
    a = a.tocsr().astype(np.float64)
    a = ((a + a.T) * 0.5).tocsr()
    degree = np.asarray(a.sum(axis=1)).ravel()
    inv = np.zeros_like(degree)
    positive = degree > 0
    inv[positive] = 1.0 / np.sqrt(degree[positive])
    scale = sparse.diags(inv, format="csr")
    s = (scale @ a @ scale).tocsr()
    g = (s + 0.5 * (s @ s)).tocsr()
    g.setdiag(0.0)
    g.eliminate_zeros()
    return s, g, degree


def build_target(adjacency, item_ids, *, builder, normalized_operator, scalars: dict,
                 raw: np.ndarray, valid: np.ndarray,
                 curvatures: np.ndarray, block_scales: np.ndarray,
                 gamma: float = GAMMA, seed: int = SEED, rank: int = RANK):
    """Return (arrays, identity).

    ``normalized_operator(graph)`` returns the Phase 1 normalised operator ``S``
    (graph operator after degree normalisation). ``builder(graph, item_ids, ...)``
    is the frozen Phase 1 pipeline and is used verbatim for the degenerate cases.
    """
    item_ids = np.asarray(item_ids, dtype=np.int64)
    c = np.asarray(curvatures, dtype=np.float64)
    if is_degenerate(c, gamma):
        arrays = builder(adjacency, item_ids, seed=seed, rank=rank)
        identity = {
            "rule_id": "canp.u1b.node_potential.degenerate",
            "kernel_active": False,
            "kappa": 0.0,
            "gamma": float(gamma),
            "c0": C0,
            "z_clip": Z,
            "degenerate": True,
            "potential_stage": "not_applied",
            "constants": {"C0": C0, "gamma": GAMMA, "Z": Z, "EPS": EPS},
            "target_digest": str(arrays["content_digest"]),
        }
        return arrays, identity
    valid = np.asarray(valid, dtype=bool)
    score = curvature_score(raw, c, block_scales)
    z = robust_z(score, valid)
    p = np.exp(kappa(c) * float(gamma) * z)
    s = normalized_operator(adjacency)
    s = ((s + s.T) * 0.5).tocsr()
    sprime = weighted_adjacency(s, p)  # S' = D_p S D_p, zero diagonal, symmetric
    g = (sprime + 0.5 * (sprime @ sprime)).tocsr()
    g.setdiag(0.0)
    g.eliminate_zeros()
    new_valid = np.asarray(g.sum(axis=1)).ravel() > 0
    raw_coords = GC.truncated_svd(g, rank=rank, seed=seed).astype(np.float64)
    coords, mu, sd = GC.standardize(raw_coords, new_valid)
    arrays = {
        "raw": raw_coords.astype(np.float32),
        "coords": coords.astype(np.float32),
        "mu": mu.astype(np.float32),
        "sd": sd.astype(np.float32),
        "valid": new_valid.astype(np.uint8),
        "item_ids": item_ids.astype(np.int64),
    }
    arrays["content_digest"] = np.asarray(GC._digest_arrays(arrays, scalars))
    arrays.update(scalars)
    identity = {
        "rule_id": "canp.u1b.node_potential.normalized_operator",
        "kernel_active": True,
        "kappa": kappa(c),
        "gamma": float(gamma),
        "c0": C0,
        "z_clip": Z,
        "degenerate": False,
        "potential_stage": "normalized_operator",
        "constants": {"C0": C0, "gamma": GAMMA, "Z": Z, "EPS": EPS},
        "p_min": float(p.min()), "p_median": float(np.median(p)), "p_max": float(p.max()),
        "z_abs_max": float(np.abs(z).max()),
        "weights_min": float(sprime.data.min()) if sprime.nnz else 0.0,
        "weights_max": float(sprime.data.max()) if sprime.nnz else 0.0,
        "operator_delta_nnz": int((sprime - s).nnz),
        "edges": int(sprime.nnz),
        "valid": int(new_valid.sum()),
        "score_min": float(score.min()), "score_max": float(score.max()),
        "target_digest": str(arrays["content_digest"]),
    }
    return arrays, identity


def torch_potential(curvatures, raw, valid, block_scales, gamma: float = GAMMA):
    """Differentiable p for gradcheck (float64). Mirrors the numpy definition."""
    import torch

    c = torch.as_tensor(curvatures, dtype=torch.float64)
    r = torch.as_tensor(raw, dtype=torch.float64)
    scales = torch.as_tensor(block_scales, dtype=torch.float64)
    mask = torch.as_tensor(np.asarray(valid, dtype=bool))
    blocks = r.reshape(r.shape[0], BLOCKS, BLOCK_WIDTH)
    u = torch.linalg.norm(blocks, dim=2) / scales[None, :]
    direction = c / (torch.linalg.norm(c) + EPS)
    score = u @ direction
    values = score[mask]
    median = torch.median(values)
    q75 = torch.quantile(values, 0.75)
    q25 = torch.quantile(values, 0.25)
    scale = (q75 - q25) / 1.349
    z_valid = torch.clamp((values - median) / (scale + EPS), -Z, Z)
    z = torch.zeros_like(score).index_put((torch.nonzero(mask).squeeze(1),), z_valid)
    kappa_t = torch.linalg.norm(c) / (torch.linalg.norm(c) + C0)
    return torch.exp(kappa_t * gamma * z)


def save_target(arrays, identity, target_path: Path, identity_path: Path) -> tuple[Path, Path]:
    target_path = Path(target_path)
    identity_path = Path(identity_path)
    GC.save_arrays(target_path, arrays)
    payload = dict(identity)
    payload["target_path"] = str(target_path)
    payload["target_sha256"] = hashlib.sha256(target_path.read_bytes()).hexdigest()
    payload["target_digest"] = str(arrays["content_digest"])
    identity_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return target_path, identity_path


def load_identity(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
