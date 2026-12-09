"""PRQ-KMeans post-hoc tokenizer (arXiv:2608.24207v2, Issue #977).

Implements the paper's three components on frozen item embeddings:
* global component removal before level 1;
* Top-k soft centroid refinement with cosine scores, ``k=2`` and ``beta=15``
  for the 256-256-256 public-benchmark setting (25 refinement iterations);
* projection residual ``v* = r - (r^T c / ||c||^2) c`` followed by L2
  normalisation, repeated level by level.

No decoder and no gradient training: ``fit_prq`` fits the three codebooks,
``encode_prq`` assigns SIDs.
"""
from __future__ import annotations

import numpy as np


def _normalise(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norm, eps, None)


def global_remove(x: np.ndarray, mu: np.ndarray) -> np.ndarray:
    denom = float(mu @ mu)
    if denom <= 1e-24:
        return _normalise(x)
    coeff = (x @ mu) / denom
    return _normalise(x - coeff[:, None] * mu[None, :])


def projection_residual(r: np.ndarray, c: np.ndarray) -> np.ndarray:
    denom = np.sum(c * c, axis=1, keepdims=True)
    coeff = np.sum(r * c, axis=1, keepdims=True) / np.clip(denom, 1e-24, None)
    return _normalise(r - coeff * c)


def _cosine_scores(r: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    rn = _normalise(r)
    cn = _normalise(centroids)
    return rn @ cn.T


def soft_topk_weights(scores: np.ndarray, topk: int, beta: float) -> np.ndarray:
    """Top-k cosine soft weights, normalised over the k candidates."""
    size = scores.shape[1]
    k = min(int(topk), size)
    top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    top_scores = np.take_along_axis(scores, top, axis=1)
    weights = np.exp(beta * (top_scores - top_scores.max(axis=1, keepdims=True)))
    weights /= weights.sum(axis=1, keepdims=True)
    out = np.zeros_like(scores)
    np.put_along_axis(out, top, weights, axis=1)
    return out


def _fit_level(residual: np.ndarray, size: int, topk: int, beta: float,
               iterations: int, rng: np.random.Generator) -> np.ndarray:
    n = residual.shape[0]
    picks = rng.choice(n, size=size, replace=n < size)
    centroids = residual[picks].copy()
    k = min(int(topk), size)
    for _ in range(int(iterations)):
        scores = _cosine_scores(residual, centroids)
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        top_scores = np.take_along_axis(scores, top, axis=1)
        weights = np.exp(beta * (top_scores - top_scores.max(axis=1, keepdims=True)))
        weights /= weights.sum(axis=1, keepdims=True)
        mass = np.zeros(size, dtype=np.float64)
        sums = np.zeros_like(centroids)
        for slot in range(k):
            index = top[:, slot]
            np.add.at(mass, index, weights[:, slot])
            np.add.at(sums, index, residual * weights[:, slot, None])
        alive = mass > 0
        centroids[alive] = sums[alive] / mass[alive, None]
        # Empty candidates keep their previous centre; the paper samples K
        # residuals and does not define another re-seed rule.
    return centroids.astype(np.float32)


def fit_prq(embeddings: np.ndarray, sizes: tuple[int, ...], topk: int = 2,
            beta: float = 15.0, iterations: int = 25, seed: int = 42) -> dict:
    x = np.asarray(embeddings, dtype=np.float64)
    xbar = _normalise(x)
    mu = xbar.mean(axis=0)
    residual = global_remove(xbar, mu)
    rng = np.random.default_rng(seed)
    codebooks = []
    for level, size in enumerate(sizes):
        centroids = _fit_level(residual, int(size), topk, beta, iterations, rng)
        codebooks.append(centroids)
        scores = _cosine_scores(residual, centroids)
        codes = scores.argmax(axis=1)
        residual = projection_residual(residual, centroids[codes])
    return {"mu": mu.astype(np.float32), "codebooks": codebooks,
            "topk": int(topk), "beta": float(beta), "iterations": int(iterations)}


def encode_prq(embeddings: np.ndarray, state: dict):
    x = np.asarray(embeddings, dtype=np.float64)
    xbar = _normalise(x)
    mu = np.asarray(state["mu"], dtype=np.float64)
    residual = global_remove(xbar, mu)
    tokens = []
    residuals = []
    for centroids in state["codebooks"]:
        centroids = np.asarray(centroids, dtype=np.float64)
        residuals.append(residual.copy())
        codes = _cosine_scores(residual, centroids).argmax(axis=1)
        tokens.append(codes.astype(np.int64))
        residual = projection_residual(residual, centroids[codes])
    return np.stack(tokens, axis=1), residuals, residual


def collision(tokens: np.ndarray) -> float:
    unique = len(np.unique(tokens, axis=0))
    return float(1.0 - unique / len(tokens))


def diagnostics(tokens: np.ndarray, codebooks: list[np.ndarray],
                residuals: list[np.ndarray]) -> dict:
    levels = []
    for level, centroids in enumerate(codebooks):
        codes = tokens[:, level]
        counts = np.bincount(codes, minlength=len(centroids)).astype(np.float64)
        prior = counts / counts.sum()
        used = np.flatnonzero(counts > 0)
        p = counts[used] / counts.sum()
        sigma2 = float(np.asarray(residuals[level], dtype=np.float64).var(axis=0).mean())
        centers = np.asarray(centroids, dtype=np.float64)[used]
        dist2 = ((centers[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        kernel = np.exp(-dist2 / (4.0 * max(sigma2, 1e-24)))
        overlap = float(np.sum(p[:, None] * p[None, :] * kernel))
        levels.append({"level": level, "used_codes": int(len(used)),
                       "perplexity": float(np.exp(-np.sum(p * np.log(p)))),
                       "O_pi": overlap, "K_eff": float(1.0 / overlap) if overlap > 0 else float("inf"),
                       "sigma2": sigma2})
    unique = len(np.unique(tokens, axis=0))
    return {"levels": levels,
            "active_codes": [row["used_codes"] for row in levels],
            "perplexity": [row["perplexity"] for row in levels],
            "O_pi": float(max(row["O_pi"] for row in levels)),
            "K_eff": float(min(row["K_eff"] for row in levels)),
            "collision": float(1.0 - unique / len(tokens)),
            "raw_unique": int(unique), "items": int(len(tokens))}
