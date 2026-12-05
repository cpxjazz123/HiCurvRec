"""Directed FFL embedding and learnable-curvature target mixing (issue #683)."""
from __future__ import annotations

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import svds

import graphffl as GFFL

EPS = 1e-8


def directed_embedding(forward_path, rank: int = 32) -> np.ndarray:
    """Deterministic top-32 right singular vectors of D^-1 W (directed)."""
    graph = GFFL.binary_forward(GFFL.load_forward(forward_path))
    degree = np.asarray(graph.sum(axis=1)).ravel()
    inv = np.zeros_like(degree, dtype=np.float64)
    positive = degree > 0
    inv[positive] = 1.0 / degree[positive]
    p = (sparse.diags(inv, format="csr") @ graph).tocsr()
    n = p.shape[0]
    v0 = np.ones(n, dtype=np.float64)
    u, s, vt = svds(p, k=rank, which="LM", v0=v0)
    embedding = np.asarray(vt.T, dtype=np.float32)
    # Fix the SVD sign deterministically: largest-magnitude entry positive.
    for column in range(embedding.shape[1]):
        idx = int(np.argmax(np.abs(embedding[:, column])))
        if embedding[idx, column] < 0:
            embedding[:, column] *= -1.0
    if not np.isfinite(embedding).all():
        raise ValueError("directed embedding contains non-finite values")
    return np.ascontiguousarray(embedding, dtype=np.float32)


def alpha_clamp_straight(theta: torch.Tensor) -> torch.Tensor:
    """Forward clamp(theta,0,1), straight-through gradient at the boundary."""
    clamped = torch.clamp(theta, 0.0, 1.0)
    return clamped + (theta - theta.detach())


def curvature_from_theta(theta: torch.Tensor, c_max: float = 0.5) -> torch.Tensor:
    return c_max * torch.tanh(theta)


def exp_map(z: torch.Tensor, c) -> torch.Tensor:
    """Origin exponential map for signed c; c=0 is identity."""
    if float(c.detach() if torch.is_tensor(c) else c) == 0.0:
        # First-order expansion keeps a nonzero d/dc at the Euclidean point
        # while the forward value remains exactly z.
        r2 = (z * z).sum(dim=-1, keepdim=True)
        return z - c * z * r2 / 6.0
    q = torch.sqrt(c.abs()) if torch.is_tensor(c) else torch.sqrt(torch.tensor(abs(float(c))))
    norm = torch.linalg.vector_norm(z, dim=-1, keepdim=True)
    scaled = q * norm
    if float(c.detach() if torch.is_tensor(c) else c) > 0:
        scale = torch.where(norm > EPS, torch.sin(scaled) / (q * norm), torch.ones_like(norm))
    else:
        scale = torch.where(norm > EPS, torch.sinh(scaled) / (q * norm), torch.ones_like(norm))
    return z * scale


def mixed_target(t0: torch.Tensor, directed: torch.Tensor, c, alpha: torch.Tensor) -> torch.Tensor:
    """T = T0 + alpha*(exp_c(R) - T0); alpha=0 is exactly T0."""
    return t0 + alpha * (exp_map(directed, c) - t0)
