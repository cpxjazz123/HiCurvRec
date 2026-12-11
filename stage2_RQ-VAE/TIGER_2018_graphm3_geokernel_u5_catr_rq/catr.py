"""Curvature-Aware Top-K Re-ranking (CATR), inference-only.

Uses only the item calibration coordinates; no behaviour, SID or structural signal.
Constants are pre-registered and shared across all five candidates.
"""
from __future__ import annotations

import numpy as np

C0 = 1.0
GAMMA = 1.0
LAMBDA = 0.5
K = 20
EPS = 1e-12


def curvature_gain(curvatures) -> float:
    """Bounded gain ``||c|| / (||c|| + C0)`` in ``[0, 1)``."""
    c = np.asarray(curvatures, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(c))
    return 0.0 if n <= 0.0 else n / (n + C0)


def manifold_similarity(query, candidate) -> float:
    """Cosine similarity on the raw manifold calibration, finite for zero vectors."""
    q = np.asarray(query, dtype=np.float64).reshape(-1)
    x = np.asarray(candidate, dtype=np.float64).reshape(-1)
    denom = float(np.linalg.norm(q) * np.linalg.norm(x)) + EPS
    return float(np.dot(q, x) / denom)


def curvature_kernel(query, candidate, curvatures) -> float:
    """Positive bounded kernel ``exp(kappa * GAMMA * s(q, i))``."""
    kappa = curvature_gain(curvatures)
    return float(np.exp(kappa * GAMMA * manifold_similarity(query, candidate)))


def zscore(scores) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    mu = float(s.mean())
    sd = float(s.std())
    if sd <= EPS:
        return np.zeros_like(s)
    return (s - mu) / sd


def rerank(candidates, query_raw, candidate_raw, curvatures,
           lam: float = LAMBDA, top_k: int = K):
    """Return ``[(item, score)]`` sorted by the fused score.

    ``c == 0`` or ``lam == 0`` returns the original ranking bit-for-bit.
    """
    items = [int(item) for item, _ in candidates]
    scores = np.asarray([float(score) for _, score in candidates], dtype=np.float64)
    n = min(len(items), max(0, int(top_k)))
    if n == 0:
        return []
    c = np.asarray(curvatures, dtype=np.float64).reshape(-1)
    if float(np.abs(c).sum()) == 0.0 or float(lam) == 0.0 or curvature_gain(c) == 0.0:
        return [(items[i], float(scores[i])) for i in range(n)]
    kappa = curvature_gain(c)
    sims = np.asarray(
        [manifold_similarity(query_raw, candidate_raw[items[i]]) for i in range(len(items))],
        dtype=np.float64,
    )
    fused = zscore(scores) + float(lam) * kappa * sims
    order = np.argsort(-fused, kind="stable")[:n]
    return [(items[i], float(fused[i])) for i in order]
