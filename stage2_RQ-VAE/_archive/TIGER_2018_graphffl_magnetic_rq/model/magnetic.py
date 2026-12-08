"""Issue #706: magnetic Laplacian complex phase with learnable curvature.

For the frozen directed forward graph ``W`` (zero diagonal):

    A_s = W + W^T
    S   = sign(W - W^T)
    L_q = diag(A_s 1) - A_s * exp(i * 2*pi*q*S),   q = 0.25

``S`` is antisymmetric and ``A_s`` symmetric, so ``L_q`` is Hermitian.  The
embedding takes the 16 eigenvectors with the largest eigenvalues, fixes each
global phase deterministically, and concatenates real and imaginary parts into
32 real coordinates.  At ``q=0`` the Laplacian is the ordinary real symmetric
Laplacian and the imaginary block is zero.

The readout target is curved by ``exp_c`` and gated by ``alpha``:

    c = c_max * tanh(theta_c)
    alpha = clamp(theta_alpha, 0, 1)
    T = (1 - alpha) * T0 + alpha * exp_c(R)
"""
from __future__ import annotations

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import eigsh

import graphffl as GFFL

RANK = 32
NEIG = RANK // 2
FLUX_Q = 0.25
EPS = 1e-8


def _canonical(matrix):
    matrix = matrix.tocsr().copy()
    matrix.sum_duplicates()
    matrix.sort_indices()
    matrix.eliminate_zeros()
    return matrix


def magnetic_laplacian(graph, *, q: float = FLUX_Q) -> sparse.csr_matrix:
    import numbers

    if not isinstance(q, numbers.Real) or float(q) < 0.0:
        raise ValueError("the flux parameter must be a non-negative real")
    w = _canonical(sparse.csr_matrix(graph).astype(np.float64))
    if w.shape[0] != w.shape[1]:
        raise ValueError("forward graph must be square")
    w.setdiag(0.0)
    w.eliminate_zeros()
    a_s = _canonical(w + w.T)
    difference = _canonical(w - w.T)
    s = difference.copy()
    s.data = np.sign(s.data)
    s = _canonical(s)
    delta = s.astype(np.complex128)
    delta.data = np.exp(1j * (2.0 * np.pi * float(q) * s.data)) - 1.0
    h = _canonical(a_s + a_s.multiply(delta))
    asymmetry = h - h.getH()
    if asymmetry.nnz and abs(asymmetry).max() > 1e-10:
        raise ValueError("magnetic connection is not Hermitian")
    degree = np.asarray(a_s.sum(axis=1)).ravel()
    return _canonical(sparse.diags(degree, format="csr") - h).astype(np.complex128)


def _fix_phase(vecs: np.ndarray) -> np.ndarray:
    fixed = np.array(vecs, copy=True)
    for column in range(fixed.shape[1]):
        vector = fixed[:, column]
        idx = int(np.argmax(np.abs(vector)))
        pivot = vector[idx]
        if abs(pivot) <= EPS:
            raise ValueError("an eigenvector is numerically zero")
        fixed[:, column] = vector * (abs(pivot) / pivot)
    return fixed


def magnetic_embedding(graph, *, rank: int = RANK, q: float = FLUX_Q) -> np.ndarray:
    if rank != RANK:
        raise ValueError("the frozen contract requires rank 32")
    lap = magnetic_laplacian(graph, q=q)
    n = lap.shape[0]
    if n <= 512:
        vals, vecs = np.linalg.eigh(lap.toarray())
    else:
        vals, vecs = eigsh(lap, k=min(NEIG, n - 1), which="LA",
                           v0=np.ones(n, dtype=np.complex128), tol=1e-8,
                           maxiter=20000)
        order = np.argsort(vals)
        vals, vecs = vals[order], vecs[:, order]
    take = min(NEIG, vecs.shape[1])
    vecs = _fix_phase(vecs[:, vecs.shape[1] - take:])
    raw = np.concatenate([vecs.real, vecs.imag], axis=1).astype(np.float32)
    if raw.shape[1] < RANK:
        raw = np.pad(raw, ((0, 0), (0, RANK - raw.shape[1])))
    if raw.shape[1] != RANK:
        raise ValueError("the embedding does not have the frozen rank")
    if not np.isfinite(raw).all():
        raise ValueError("magnetic embedding contains non-finite values")
    return np.ascontiguousarray(raw, dtype=np.float32)


def standardize(raw: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = np.asarray(valid, dtype=bool)
    if not valid.any():
        raise ValueError("no valid rows for standardisation")
    mu = raw[valid].mean(axis=0)
    sd = raw[valid].std(axis=0)
    sd = np.where(sd > EPS, sd, 1.0)
    coords = np.zeros_like(raw)
    coords[valid] = (raw[valid] - mu) / sd
    return np.clip(coords, -5.0, 5.0).astype(np.float32), mu.astype(np.float32), sd.astype(np.float32)


def alpha_clamp_straight(theta: torch.Tensor) -> torch.Tensor:
    """Forward clamp to [0,1], identity gradient even at the boundary."""
    return torch.clamp(theta, 0.0, 1.0) + (theta - theta.detach())


def curvature_from_theta(theta: torch.Tensor, c_max: float = 0.5) -> torch.Tensor:
    return c_max * torch.tanh(theta)


def exp_map(z: torch.Tensor, c) -> torch.Tensor:
    """Origin exponential map for signed curvature; c=0 is exactly identity."""
    value = float(c.detach() if torch.is_tensor(c) else c)
    if value == 0.0:
        r2 = (z * z).sum(dim=-1, keepdim=True)
        return z - c * z * r2 / 6.0
    q = torch.sqrt(c.abs()) if torch.is_tensor(c) else torch.sqrt(torch.tensor(abs(value)))
    norm = torch.linalg.vector_norm(z, dim=-1, keepdim=True)
    scaled = q * norm
    safe_norm = torch.where(norm > EPS, norm, torch.ones_like(norm))
    denominator = q * safe_norm
    if value > 0:
        ratio = torch.sin(scaled) / denominator
    else:
        ratio = torch.sinh(scaled) / denominator
    scale = torch.where(norm > EPS, ratio, torch.ones_like(norm))
    return z * scale


def mixed_target(t0: torch.Tensor, magnetic: torch.Tensor, c, alpha: torch.Tensor) -> torch.Tensor:
    return t0 + alpha * (exp_map(magnetic, c) - t0)
