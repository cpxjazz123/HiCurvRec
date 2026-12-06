"""Issue #738: executable unified adaptive curvature kernel template.

This module is deliberately motif-agnostic.  A caller supplies:
  * the binary/symmetric motif adjacency A,
  * one product-manifold block distance per edge, shape (nnz, 4),
  * the fitted block curvatures c and median bandwidths sigma,
  * the held-out distortion gain g in [0, 1).

The only free formula is:

    r_k = d_k / sigma_k
    E   = sum_k c_k * (1 - r_k^2)
    K   = exp(g * alpha * tanh(E))
    A'  = A * K

with alpha fixed to 1.0 here.  The formula is a single energy, not a product
of independently tuned kernels.  Positive blocks enhance locally tight edges
and damp long edges; negative blocks contribute the complementary signed
cross-subspace weight; a flat block contributes exactly zero.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import sparse

BLOCKS = 4
ALPHA = 1.0
MAX_EXPONENT = 50.0


def _as_blocks(values) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != (BLOCKS,):
        raise ValueError("four block values are required")
    if not np.isfinite(arr).all():
        raise ValueError("block values must be finite")
    return arr


def unified_energy(block_distances, sigmas, curvatures) -> np.ndarray:
    """Signed, curvature-weighted, median-standardized block energy."""
    d = np.asarray(block_distances, dtype=np.float64)
    s = _as_blocks(sigmas)
    c = _as_blocks(curvatures)
    if d.ndim != 2 or d.shape[1] != BLOCKS:
        raise ValueError("block_distances must have shape (edges, 4)")
    if not np.isfinite(d).all() or np.any(d < 0):
        raise ValueError("block distances must be finite and non-negative")
    if np.any(s <= 0):
        raise ValueError("sigma_k must be positive")
    # c_k * (1 - d_k^2 / sigma_k^2); this is sign-preserving, unlike |c|.
    return (c.reshape(1, -1) * (1.0 - (d / s.reshape(1, -1)) ** 2)).sum(axis=1)


def unified_kernel(block_distances, sigmas, curvatures, gain: float,
                   alpha: float = ALPHA) -> np.ndarray:
    """Bounded positive kernel K in [exp(-g*alpha), exp(+g*alpha)]."""
    d = np.asarray(block_distances, dtype=np.float64)
    c = _as_blocks(curvatures)
    if not np.isfinite(gain) or not 0.0 <= gain < 1.0:
        raise ValueError("gain must lie in [0, 1)")
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must lie in (0, 1]")
    if gain == 0.0 or np.all(c == 0.0):
        return np.ones(d.shape[0], dtype=np.float64)
    exponent = float(gain) * float(alpha) * np.tanh(
        unified_energy(d, sigmas, c))
    return np.exp(np.clip(exponent, -MAX_EXPONENT, MAX_EXPONENT))


def grouped_v1_kernel(d_negative, d_positive, sigma_negative, sigma_positive,
                      gain: float, alpha: float = 0.5) -> np.ndarray:
    """Exact two-group #729 special case: E = r_-^2 - r_+^2."""
    dn = np.asarray(d_negative, dtype=np.float64)
    dp = np.asarray(d_positive, dtype=np.float64)
    if dn.shape != dp.shape:
        raise ValueError("group distance shape mismatch")
    if not np.isfinite(gain) or not 0.0 <= gain < 1.0:
        raise ValueError("gain must lie in [0, 1)")
    if not (sigma_negative > 0 and sigma_positive > 0):
        raise ValueError("group sigmas must be positive")
    if gain == 0.0:
        return np.ones_like(dn)
    energy = (dn / float(sigma_negative)) ** 2 - (dp / float(sigma_positive)) ** 2
    return np.exp(np.clip(float(gain) * float(alpha) * np.tanh(energy),
                          -MAX_EXPONENT, MAX_EXPONENT))


def kernel_adjacency(adjacency, block_distances, sigmas, curvatures,
                     gain: float, alpha: float = ALPHA) -> sparse.csr_matrix:
    """Apply the unified kernel to a symmetric adjacency without self-loops."""
    a = sparse.csr_matrix(adjacency, dtype=np.float64)
    if a.shape[0] != a.shape[1] or (a - a.T).nnz != 0:
        raise ValueError("adjacency must be square and symmetric")
    a.setdiag(0.0)
    a.eliminate_zeros()
    if np.asarray(block_distances).shape[0] != a.nnz:
        raise ValueError("one block-distance row per adjacency nonzero is required")
    weights = unified_kernel(block_distances, sigmas, curvatures, gain, alpha)
    out = a.copy()
    out.data = np.asarray(out.data, dtype=np.float64) * weights
    out.setdiag(0.0)
    out.eliminate_zeros()
    out = ((out + out.T) * 0.5).tocsr()
    out.eliminate_zeros()
    if (out - out.T).nnz != 0 or np.any(out.data <= 0.0):
        raise ValueError("invalid unified-kernel adjacency")
    return out


@dataclass(frozen=True)
class TemplateSpec:
    """Frozen stage-three protocol for the four undirected motifs."""
    rank: int = 32
    seed: int = 42
    second_order: float = 0.5
    alpha: float = ALPHA
    first_validation_motif: str = "graphwedge"
    first_validation_reference: int = 2451
    motifs: tuple[str, ...] = ("graphwedge", "graphm4", "graphm3", "graphrecip")


if __name__ == "__main__":
    mixed = np.asarray([-0.7, -0.5, 0.4, 0.3])
    positive = np.asarray([0.7, 0.5, 0.4, 0.3])
    zeros = np.zeros(4)
    sigmas = np.asarray([1.0, 1.2, 0.8, 1.1])
    blocks = np.asarray([[0.5, 0.5, 0.5, 0.5],
                         [2.0, 2.0, 2.0, 2.0],
                         [1.0, 1.0, 1.0, 1.0]])
    z = unified_kernel(blocks, sigmas, zeros, 0.9)
    assert np.allclose(z, 1.0)
    near = unified_kernel(blocks, sigmas, positive, 0.9)
    far = unified_kernel(blocks, sigmas, positive, 0.9)
    assert near[0] > 1.0 and far[1] < 1.0
    mix = unified_kernel(blocks, sigmas, mixed, 0.9)
    assert np.all(mix >= np.exp(-0.9) - 1e-12)
    assert np.all(mix <= np.exp(0.9) + 1e-12)
    assert abs(float(grouped_v1_kernel(np.array([1.0]), np.array([1.0]), 1.0, 1.0, 0.9)[0]) - 1.0) < 1e-15
    print("UNIFIED_TEMPLATE_OK", {"mixed": mix.tolist(), "positive": near.tolist()})
