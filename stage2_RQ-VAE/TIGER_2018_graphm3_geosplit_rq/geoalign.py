"""Issue #528: diameter-normalised constant-curvature product-manifold readout.

The Euclidean RQ-VAE backbone is untouched.  Geometry lives only in the readout:
the 32-dimensional head output is split into four 8-dimensional parts, each part
lives on a constant-curvature manifold with a learned signed curvature
``c_k = C_MAX * tanh(alpha_k)``, and the distance to the frozen motif target is
the Riemannian geodesic distance normalised by the reference-diameter ratio
``D_k(0) / D_k(c_k)``.

Numeric contract (see ``results/research/issue528/CONTRACT.md``):

* hyperbolic branch (``c < -C_EPS``): the all-negative-exponent identity; every
  exponential is bounded, so ``r = 1e6`` stays finite in forward and backward;
* sphere branch (``c > +C_EPS``): the #517 fourth-order soft clamp keeps
  ``s * r_tilde < BETA < pi/2``, so ``sin`` stays positive and no fold-over;
* Euclidean window (``|c| <= C_EPS``): ``d^2 = max(e^2 - c*w^2/3, eps^2)`` with
  the exact first-order curvature term.

At ``c = 0`` the module returns ``||u - v||`` and the loss reduces to the frozen
element-wise Huber loss in the small-error region (the ``1/sqrt(8)`` block scale
makes the constants match exactly).

The curvature is intentionally *not* trained by an aux loss on alpha; it is a
parameter group so Stage2 optimises it.  Diameter normalisation is recomputed
from the frozen reference pairs on every forward; nothing about the target
distribution is re-estimated during training.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PARTS = 4
SUB_DIM = 8
C_MAX = 0.5
C_EPS = 1e-6
BETA = 1.35
DIST_EPS = 1e-12
HUBER_DELTA = 1.0
REF_PAIRS = 4096
SEED = 42
PREFIX_WEIGHT = 0.25


def curvatures(alpha: torch.Tensor) -> torch.Tensor:
    """Signed bounded curvatures ``c_k in (-C_MAX, +C_MAX)``."""
    return C_MAX * torch.tanh(alpha)


def _parts(u: torch.Tensor) -> torch.Tensor:
    if u.shape[-1] != PARTS * SUB_DIM:
        raise ValueError(f"expected {PARTS * SUB_DIM} dims, got {u.shape[-1]}")
    return u.reshape(*u.shape[:-1], PARTS, SUB_DIM)


def geodesic_distance(u: torch.Tensor, v: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Per-part constant-curvature geodesic distance, shape ``(..., PARTS)``.

    ``u`` and ``v`` are dimensionless tangent vectors of shape ``(..., 32)``;
    ``c`` is a length-4 tensor.  All math runs in float64; the result is cast
    back to the input dtype.  Every branch is evaluated with a clamped curvature
    so the *unselected* branch is finite and its zero-weighted backward cannot
    produce NaN (the #527 failure mode).
    """
    dtype = u.dtype
    u = _parts(u).to(torch.float64)
    v = _parts(v).to(torch.float64)
    c = c.to(device=u.device, dtype=torch.float64).reshape(1, PARTS)

    r_u = u.norm(dim=-1)                        # (..., PARTS)
    r_v = v.norm(dim=-1)
    dot = (u * v).sum(dim=-1)
    denom = (r_u * r_v).clamp_min(DIST_EPS)
    cos = (dot / denom).clamp(-1.0, 1.0)
    sin2 = ((1.0 - cos) * 0.5).clamp(0.0, 1.0)
    e2 = (u - v).pow(2).sum(dim=-1)
    w2 = (r_u.pow(2) * r_v.pow(2) - dot.pow(2)).clamp_min(0.0)

    # --- hyperbolic: only negative-exponent terms -------------------------
    c_h = c.clamp(max=-C_EPS)
    s_h = torch.sqrt(-c_h)
    a = s_h * r_u
    b = s_h * r_v
    small = (a - b).abs() * 0.5
    big = (a + b) * 0.5
    e_small = torch.exp(-2.0 * small)
    e_big = torch.exp(-2.0 * big)
    e_a = torch.exp(-2.0 * a)
    e_b = torch.exp(-2.0 * b)
    q_sq = (
        torch.exp(-2.0 * (big - small)) * (1.0 - e_small).pow(2)
        + (1.0 - e_a) * (1.0 - e_b) * sin2
        + DIST_EPS ** 2
    )
    q = torch.sqrt(q_sq)
    inside = (q + torch.sqrt(q_sq + 4.0 * e_big)) * 0.5
    d_hyp = (2.0 / s_h) * (big + torch.log(inside))

    # --- sphere: fourth-order soft clamp, sin(s*r) < sin(BETA) -------------
    c_s = c.clamp(min=C_EPS)
    s_s = torch.sqrt(c_s)
    soft = (1.0 + (s_s * r_u / BETA).pow(4)).pow(0.25)
    rt_u = r_u / soft
    soft_v = (1.0 + (s_s * r_v / BETA).pow(4)).pow(0.25)
    rt_v = r_v / soft_v
    angle = torch.sin(0.5 * s_s * (rt_u - rt_v)).pow(2)
    cross = torch.sin(s_s * rt_u) * torch.sin(s_s * rt_v) * sin2
    inside_s = (angle + cross + DIST_EPS ** 2).clamp_min(0.0).sqrt()
    inside_s = inside_s.clamp(max=1.0 - 1e-7)
    d_sph = (2.0 / s_s) * torch.asin(inside_s)

    # --- Euclidean window: exact first-order curvature ---------------------
    d_euc = (e2 - c / 3.0 * w2).clamp_min(DIST_EPS ** 2).sqrt()

    d = torch.where(c < -C_EPS, d_hyp, torch.where(c > C_EPS, d_sph, d_euc))
    return d.to(dtype=dtype)


class GeoAlignHead(nn.Module):
    """Linear readout + learned product-manifold curvature and diameter bank."""

    def __init__(self, coords: np.ndarray, valid: np.ndarray, *,
                 seed: int = SEED, pairs: int = REF_PAIRS):
        super().__init__()
        coords = np.asarray(coords, dtype=np.float64)
        valid = np.asarray(valid, dtype=bool)
        if coords.shape[1] != PARTS * SUB_DIM:
            raise ValueError("target coordinate width must be 32")
        if valid.shape != (coords.shape[0],) or not valid.any():
            raise ValueError("target mask mismatch")
        # Reuse the frozen graphcoord readout initialiser so c=0 is exactly the
        # baseline at epoch 0.
        from graphcoord import build_readout
        self.head = build_readout(PARTS * SUB_DIM, PARTS * SUB_DIM)
        self.alpha = nn.Parameter(torch.zeros(PARTS))
        selected = coords[valid]
        part = selected.reshape(-1, PARTS, SUB_DIM)
        tau = np.median(np.linalg.norm(part, axis=-1), axis=0)
        if np.any(tau <= 0) or not np.isfinite(tau).all():
            raise ValueError("invalid per-part scale")
        self.register_buffer("tau", torch.from_numpy(tau.astype(np.float32)))
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, selected.shape[0], size=(int(pairs), 2), dtype=np.int64)
        ref = selected[idx]                              # (M, 2, 32)
        tau3 = tau.reshape(1, PARTS, 1)
        ref_u = (ref[:, 0].reshape(-1, PARTS, SUB_DIM) / tau3).astype(np.float32)
        ref_v = (ref[:, 1].reshape(-1, PARTS, SUB_DIM) / tau3).astype(np.float32)
        self.register_buffer("ref_u", torch.from_numpy(ref_u))
        self.register_buffer("ref_v", torch.from_numpy(ref_v))
        zero = torch.zeros(PARTS, dtype=torch.float64)
        ref0 = geodesic_distance(
            torch.as_tensor(ref_u).reshape(-1, PARTS * SUB_DIM),
            torch.as_tensor(ref_v).reshape(-1, PARTS * SUB_DIM), zero,
        ).double()
        ref_d0 = ref0.pow(2).mean(dim=0).sqrt()
        if torch.any(ref_d0 <= 0):
            raise ValueError("degenerate reference diameter")
        self.register_buffer("ref_d0", ref_d0.to(torch.float32))

    def curvatures(self) -> torch.Tensor:
        return curvatures(self.alpha)

    def diameter_ratio(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(D(0)/D(c), D(0)/D(c) * D(c))`` per part, both differentiable."""
        c = self.curvatures().to(torch.float64)
        m = self.ref_u.shape[0]
        d = geodesic_distance(
            self.ref_u.reshape(m, PARTS * SUB_DIM),
            self.ref_v.reshape(m, PARTS * SUB_DIM), c.to(torch.float32),
        ).to(torch.float64)
        dc = d.pow(2).mean(dim=0).sqrt()
        ratio = (self.ref_d0.to(torch.float64) / dc).clamp_min(1e-6)
        return ratio, ratio * dc

    def normalized_distance(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Dimensionless ``d~ = D(0)/D(c) * d_c`` of shape ``(..., PARTS)``."""
        c = self.curvatures()
        ratio, _ = self.diameter_ratio()
        return geodesic_distance(u, v, c) * ratio.to(u.dtype)


def geo_alignment_loss(head: GeoAlignHead, quantized: torch.Tensor, target: torch.Tensor,
                       valid: torch.Tensor, *, weight: float = 1.0,
                       delta: float = HUBER_DELTA) -> torch.Tensor:
    """Diameter-normalised, block-scaled Huber alignment over valid rows."""
    valid = valid.to(dtype=torch.bool)
    prediction = head.head(quantized)
    if float(weight) == 0.0 or not bool(valid.any()):
        return prediction.sum() * 0.0
    tau = head.tau.to(device=quantized.device, dtype=torch.float32)
    tau_full = tau.repeat_interleave(SUB_DIM)
    scale = tau / float(SUB_DIM) ** 0.5
    u = prediction[valid] / tau_full
    v = target[valid].to(tau.dtype) / tau_full
    distance = head.normalized_distance(u, v)              # (n, PARTS)
    per_part = distance * scale.reshape(1, PARTS)
    absolute = per_part.abs()
    huber = torch.where(absolute <= delta, 0.5 * per_part * per_part,
                        absolute - 0.5 * delta)
    return float(weight) * huber.mean()


def same_prefix_mask(tokens: torch.Tensor, levels: int = 2) -> torch.Tensor:
    """Upper-triangular mask of pairs sharing the first ``levels`` codes."""
    if tokens.ndim != 2 or tokens.shape[1] < levels:
        raise ValueError("token tensor too narrow for the prefix levels")
    key = tokens[:, 0].to(torch.int64)
    for level in range(1, levels):
        key = key * 256 + tokens[:, level].to(torch.int64)
    same = key.unsqueeze(0) == key.unsqueeze(1)
    upper = torch.triu(torch.ones_like(same), diagonal=1).to(torch.bool)
    return same & upper


def leaf_dispersion_loss(leaf: torch.Tensor, tokens: torch.Tensor,
                         levels: int = 2, eps: float = 1e-8) -> torch.Tensor:
    """Soft orthogonal dispersion of unit leaf residuals inside prefix buckets.

    Only pairs with the same discrete ``(L1, L2)`` prefix are compared; the
    loss is ``relu(cos)^2`` averaged over those pairs, so aligned leaf
    residuals are pushed apart and orthogonal/opposite pairs stop moving.
    Unit normalisation makes the loss scale-free: it cannot inflate ``|r3|``.
    """
    if leaf.shape[0] < 2:
        return leaf.sum() * 0.0
    mask = same_prefix_mask(tokens, levels)
    if not bool(mask.any()):
        return leaf.sum() * 0.0
    radius = leaf.norm(dim=-1, keepdim=True).clamp_min(eps)
    unit = leaf / radius
    cosine = unit @ unit.t()
    return (torch.relu(cosine).pow(2))[mask].mean()


__all__ = ["GeoAlignHead", "curvatures", "geodesic_distance", "geo_alignment_loss",
           "same_prefix_mask", "leaf_dispersion_loss",
           "PARTS", "SUB_DIM", "C_MAX", "C_EPS", "BETA", "PREFIX_WEIGHT"]
