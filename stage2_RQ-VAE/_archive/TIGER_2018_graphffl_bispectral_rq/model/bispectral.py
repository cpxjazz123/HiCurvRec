"""Bidirectional FFL spectral embedding and product-manifold target (issue #685)."""
from __future__ import annotations

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import svds

import graphffl as GFFL

EPS = 1e-8


def _sign_fix(matrix: np.ndarray) -> np.ndarray:
    for column in range(matrix.shape[1]):
        idx = int(np.argmax(np.abs(matrix[:, column])))
        if matrix[idx, column] < 0:
            matrix[:, column] *= -1.0
    return matrix


def bispectral_embedding(forward_path, rank: int = 16):
    """Deterministic top-16 right and left singular vectors of D^-1 W."""
    graph = GFFL.binary_forward(GFFL.load_forward(forward_path))
    degree = np.asarray(graph.sum(axis=1)).ravel()
    inv = np.zeros_like(degree, dtype=np.float64)
    positive = degree > 0
    inv[positive] = 1.0 / degree[positive]
    p = (sparse.diags(inv, format="csr") @ graph).tocsr()
    u, s, vt = svds(p, k=rank, which="LM", v0=np.ones(p.shape[0], dtype=np.float64))
    out = _sign_fix(np.asarray(vt.T, dtype=np.float32))
    inn = _sign_fix(np.asarray(u, dtype=np.float32))
    if not (np.isfinite(out).all() and np.isfinite(inn).all()):
        raise ValueError("bispectral embedding contains non-finite values")
    return (np.ascontiguousarray(out), np.ascontiguousarray(inn))


def alpha_clamp_straight(theta: torch.Tensor) -> torch.Tensor:
    clamped = torch.clamp(theta, 0.0, 1.0)
    return clamped + (theta - theta.detach())


def curvature_from_theta(theta: torch.Tensor, c_max: float = 0.5) -> torch.Tensor:
    return c_max * torch.tanh(theta)


def exp_map(z: torch.Tensor, c) -> torch.Tensor:
    if float(c.detach() if torch.is_tensor(c) else c) == 0.0:
        r2 = (z * z).sum(dim=-1, keepdim=True)
        return z - c * z * r2 / 6.0
    q = torch.sqrt(c.abs()) if torch.is_tensor(c) else torch.sqrt(torch.tensor(abs(float(c))))
    norm = torch.linalg.vector_norm(z, dim=-1, keepdim=True)
    scaled = q * norm
    denom = (q * norm).clamp_min(EPS)
    if float(c.detach() if torch.is_tensor(c) else c) > 0:
        scale = torch.where(norm > EPS, torch.sin(scaled) / denom, torch.ones_like(norm))
    else:
        scale = torch.where(norm > EPS, torch.sinh(scaled) / denom, torch.ones_like(norm))
    return z * scale


def mixed_target(t0: torch.Tensor, out: torch.Tensor, inn: torch.Tensor,
                 c_out, c_in, alpha: torch.Tensor) -> torch.Tensor:
    product = torch.cat([exp_map(out, c_out), exp_map(inn, c_in)], dim=-1)
    return t0 + alpha * (product - t0)
