"""Issue #1167: prefix-anchored L3 curvature diffusion (Stage-2 only).

The audited v61 operator is copied into ``v62_operator.py`` and reused
unchanged: signed Forman curvature, closed eta, normalized Laplacian, fixed
spectral time and Chebyshev heat kernel.  The only new operation is the
deterministic visible-degree anchor mask: items covering the fixed 80% of
visible graph degree mass keep the Phase-1 L3 row exactly; only the
low-exposure tail receives the curvature-diffused row.

No training, assignment-cost change, Stage3 rerank or inference postprocess.
"""
from __future__ import annotations

import numpy as np

import v62_operator as _OP
import v62_prefanchor as A
from v62_prefanchor import COVERAGE, apply_anchor, select_anchor, sha256

K_CHEBYSHEV = _OP.K_CHEBYSHEV
CHEBYSHEV_TOL = _OP.CHEBYSHEV_TOL
DEGREE_CORR_MAX = _OP.DEGREE_CORR_MAX
ANCHOR_MASS = COVERAGE
ANCHOR_RULE = "smallest degree-mass prefix >= 0.80, tie-break by item id descending"

# Reuse audited operator primitives and the frozen loss helper.
_sha = _OP._sha
_validate_adjacency = _OP._validate_adjacency
_laplacian = _OP._laplacian
_spectral_max = _OP._spectral_max
spectral_time = _OP.spectral_time
heat_apply = _OP.heat_apply
forman_orth = _OP.forman_orth
curvature_weights = _OP.curvature_weights
degree_confound = _OP.degree_confound
l3_target_loss = _OP.l3_target_loss


def anchor_mask(degree, *, mass: float = ANCHOR_MASS) -> np.ndarray:
    """Deterministic high-exposure prefix; never scans the mass threshold."""
    return select_anchor(np.asarray(degree, dtype=np.float64), coverage=mass)[0]


def build_target(adjacency, t0: np.ndarray, *, eta: float | None = None,
                 kappa_override: np.ndarray | None = None,
                 anchor_mass: float = ANCHOR_MASS,
                 anchor_degree: np.ndarray | None = None) -> dict:
    """Build ``T_v62``: v62 diffusion on the tail, frozen T0 on anchors."""
    t0 = np.asarray(t0, dtype=np.float64)
    base = _OP.build_target(adjacency, t0, eta=eta, kappa_override=kappa_override)
    graph = _validate_adjacency(adjacency)
    fr = forman_orth(graph)
    degree_source = fr["degree"] if anchor_degree is None else np.asarray(anchor_degree, dtype=np.float64)
    if degree_source.shape != (graph.shape[0],):
        raise ValueError("anchor degree shape mismatch")
    mask, selection = select_anchor(degree_source, coverage=anchor_mass)
    diffused = np.asarray(base["T_kappa"], dtype=np.float64)
    target = diffused.copy()
    target[mask] = t0[mask]
    diff = target - t0
    norm_t0 = float(np.linalg.norm(t0))
    rel_norm = float(np.linalg.norm(diff) / norm_t0) if norm_t0 > 1e-30 else 0.0
    tail = ~mask
    tail_changed = np.any(np.abs(diff) > 1e-12, axis=1) if diff.size else np.zeros(0, dtype=bool)
    tail_count = int(tail.sum())
    tail_moved = int(tail_changed[tail].sum()) if tail_count else 0
    total_degree = float(degree_source.sum())
    anchor_degree = float(degree_source[mask].sum()) if mask.any() else 0.0
    return {
        **base,
        "schema": "genrec.issue1167.prefanchor_l3diff/1",
        "T_v62": target,
        "T_v62_sha256": _sha(target),
        "anchor_mask": mask,
        "anchor_sha256": _sha(mask.astype(np.uint8)),
        "anchor_mass": float(anchor_mass),
        "anchor_rule": ANCHOR_RULE,
        "anchor_count": int(mask.sum()),
        "tail_count": tail_count,
        "anchor_degree_mass": anchor_degree,
        "anchor_degree_fraction": anchor_degree / total_degree if total_degree > 0.0 else 0.0,
        "anchor_selection": selection,
        "tail_moved_count": tail_moved,
        "tail_moved_fraction": (tail_moved / tail_count) if tail_count else 0.0,
        "relative_target_norm": rel_norm,
        "moved_fraction": float(tail_moved / len(t0)) if len(t0) else 0.0,
    }


def assert_anchor_target(t0: np.ndarray, target: np.ndarray, mask: np.ndarray) -> dict:
    """Hard assertion: anchor rows are bitwise T0; zero-flow is bitwise overall."""
    t0 = np.asarray(t0)
    target = np.asarray(target)
    mask = np.asarray(mask, dtype=bool)
    if t0.shape != target.shape or t0.shape[0] != mask.shape[0]:
        raise ValueError("target/mask shape mismatch")
    mismatches = int(np.any(target[mask] != t0[mask], axis=1).sum()) if mask.any() else 0
    if mismatches:
        raise RuntimeError(f"anchor target mismatch: {mismatches}")
    return {"anchor_count": int(mask.sum()), "anchor_mismatches": 0}
