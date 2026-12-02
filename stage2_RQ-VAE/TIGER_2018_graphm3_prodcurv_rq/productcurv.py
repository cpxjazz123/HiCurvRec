"""Issue #509: H x E x S product manifold with relational curvature distillation.

The manifold lives only in the readout.  The 3-level Euclidean residual VQ and
its KMeans initialization are the untouched ``graphm3`` stack, so curvature
cannot distort the codebook assignment metric (the #505/#507 failure mode).

Formulas (issue #509, verbatim contract):

* bounded curvature ``c +/- = c_max * sigmoid(alpha)``, ``c_max = 0.25``;
* bounded radial compression ``phi(u) = R tanh(||u||/R) u / (||u|| + eps)``;
* factors ``p_H = exp0(phi(v_H), -c_-)``, ``p_E = v_E``,
  ``p_S = exp0(phi(v_S), +c_+)``;
* deterministic pair set: ``K=32`` uniform offsets, pairs ``(i, i+k mod m)``;
* per-factor RMS normalization (``mean d~^2 = 1``), softmax gate ``w``;
* product distance ``D^2 = sum_m w_m d~_m^2``;
* target coordinates are log-radially compressed and RMS normalized on the
  same pairs;
* ``L_graph = w_epoch * (Huber(head(z), y) + lambda_rel * Huber(D_P, D_motif))``
  with ``lambda_rel = 1.0``; ``lambda_rel = 0`` is the ``graphm3`` path.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from curvature import dist_c, exp0, safe_norm

CMAX_DEFAULT = 0.25
RMAX_DEFAULT = 2.0
DIM_H = 10
DIM_E = 12
DIM_S = 10
PAIR_OFFSETS = 32
REL_LAMBDA = 1.0
HUBER_DELTA = 1.0
ZERO_EPS = 1e-6
TINY = 1e-24


def radial_compress(u: torch.Tensor, rmax: float = RMAX_DEFAULT) -> torch.Tensor:
    """Bounded smooth radial compression; ``||phi(u)|| < rmax`` for every ``u``."""
    norm = safe_norm(u, keepdim=True)
    scale = float(rmax) * torch.tanh(norm / float(rmax)) / (norm + ZERO_EPS)
    return scale * u


def log_radial_compress(y: torch.Tensor) -> torch.Tensor:
    """``log(1+||y||)/||y|| * y``: kills the heavy tail of standardized coords."""
    norm = safe_norm(y, keepdim=True)
    scale = torch.log1p(norm) / (norm + ZERO_EPS)
    return scale * y


def rms_normalize(distance: torch.Tensor) -> torch.Tensor:
    """Divide by the RMS so that ``mean(normalized**2) == 1``."""
    rms = torch.sqrt((distance * distance).mean().clamp_min(TINY))
    return distance / rms


def pair_indices(rows: int, device: torch.device | None = None):
    """Deterministic ``K=32`` uniform-offset pairs over ``rows`` valid items."""
    count = int(rows)
    if count < 2:
        return None
    base = torch.arange(count, device=device)
    offsets = torch.arange(1, PAIR_OFFSETS + 1, device=device)
    right = (base.unsqueeze(0) + offsets.unsqueeze(1)) % count
    left = base.unsqueeze(0).expand_as(right)
    keep = left != right
    return left[keep], right[keep]


class ProductCurv(nn.Module):
    """Five geometry parameters: ``alpha_-, alpha_+, gamma_H, gamma_E, gamma_S``."""

    def __init__(self, cmax: float = CMAX_DEFAULT, rmax: float = RMAX_DEFAULT):
        super().__init__()
        self.cmax = float(cmax)
        self.rmax = float(rmax)
        self.alpha_h = nn.Parameter(torch.zeros(()))
        self.alpha_s = nn.Parameter(torch.zeros(()))
        self.gamma = nn.Parameter(torch.zeros(3))

    def c_minus(self) -> torch.Tensor:
        return self.cmax * torch.sigmoid(self.alpha_h)

    def c_plus(self) -> torch.Tensor:
        return self.cmax * torch.sigmoid(self.alpha_s)

    def gate(self) -> torch.Tensor:
        return torch.softmax(self.gamma, dim=0)

    def factor_points(self, vector: torch.Tensor):
        v_h = vector[..., :DIM_H]
        v_e = vector[..., DIM_H:DIM_H + DIM_E]
        v_s = vector[..., DIM_H + DIM_E:]
        p_h = exp0(radial_compress(v_h, self.rmax), -self.c_minus())
        p_s = exp0(radial_compress(v_s, self.rmax), self.c_plus())
        return p_h, v_e, p_s

    def factor_distances(self, vector: torch.Tensor, left, right):
        p_h, p_e, p_s = self.factor_points(vector)
        d_h = dist_c(p_h[left], p_h[right], -self.c_minus())
        d_e = safe_norm(p_e[left] - p_e[right])
        d_s = dist_c(p_s[left], p_s[right], self.c_plus())
        return d_h, d_e, d_s


def _product_sq(prod: ProductCurv, vector: torch.Tensor, left, right) -> torch.Tensor:
    d_h, d_e, d_s = prod.factor_distances(vector, left, right)
    d_h = rms_normalize(d_h)
    d_e = rms_normalize(d_e)
    d_s = rms_normalize(d_s)
    gate = prod.gate()
    return gate[0] * d_h * d_h + gate[1] * d_e * d_e + gate[2] * d_s * d_s


def target_distances(target: torch.Tensor, left, right) -> torch.Tensor:
    compressed = log_radial_compress(target)
    distance = safe_norm(compressed[left] - compressed[right])
    return rms_normalize(distance)


def _huber(diff: torch.Tensor, delta: float) -> torch.Tensor:
    absolute = diff.abs()
    return torch.where(absolute <= delta, 0.5 * diff * diff, absolute - 0.5 * delta)


def coordinate_huber(prediction: torch.Tensor, target: torch.Tensor,
                     valid: torch.Tensor, delta: float = HUBER_DELTA) -> torch.Tensor:
    diff = prediction[valid] - target[valid]
    return _huber(diff, float(delta)).mean()


def relational_loss(prediction: torch.Tensor, target: torch.Tensor, valid: torch.Tensor,
                    prod: ProductCurv, delta: float = HUBER_DELTA) -> torch.Tensor:
    rows = int(valid.sum().item())
    pairs = pair_indices(rows, prediction.device)
    if pairs is None:
        # Degenerate batch: keep the graph attached with a zero-valued term.
        return prediction[valid].sum() * 0.0
    left, right = pairs
    predicted = prediction[valid]
    observed = target[valid]
    d2 = _product_sq(prod, predicted, left, right)
    distance = torch.sqrt(d2.clamp_min(0.0) + TINY)
    reference = target_distances(observed, left, right)
    return _huber(distance - reference, float(delta)).mean()


def product_graph_terms(head: nn.Module, prod: ProductCurv, quantized: torch.Tensor,
                        target: torch.Tensor, valid: torch.Tensor,
                        *, delta: float = HUBER_DELTA):
    """Return ``(pointwise, relational, rows)`` for diagnostics."""
    prediction = head(quantized)
    valid = valid.to(dtype=torch.bool)
    rows = int(valid.sum().item())
    if rows == 0:
        zero = prediction.sum() * 0.0
        return zero, zero, 0
    point = coordinate_huber(prediction, target, valid, delta)
    relation = relational_loss(prediction, target, valid, prod, delta)
    return point, relation, rows


def product_graph_loss(head: nn.Module, prod: ProductCurv, quantized: torch.Tensor,
                       target: torch.Tensor, valid: torch.Tensor, *,
                       weight: float = 1.0, delta: float = HUBER_DELTA,
                       lam_rel: float = REL_LAMBDA, return_parts: bool = False):
    """Ramp-weighted graph loss; ``lam_rel = 0`` is the Euclidean ``graphm3`` path."""
    if float(weight) == 0.0:
        zero = quantized.sum() * 0.0
        return (zero, {"coord": 0.0, "rel": 0.0}) if return_parts else zero
    prediction = head(quantized)
    valid = valid.to(dtype=torch.bool)
    if not bool(valid.any()):
        zero = prediction.sum() * 0.0
        return (zero, {"coord": 0.0, "rel": 0.0}) if return_parts else zero
    point = coordinate_huber(prediction, target, valid, delta)
    total = point
    relation_value = 0.0
    if float(lam_rel) != 0.0:
        relation = relational_loss(prediction, target, valid, prod, delta)
        total = total + float(lam_rel) * relation
        relation_value = float(relation.detach())
    scaled = float(weight) * total
    if not return_parts:
        return scaled
    return scaled, {"coord": float(point.detach()), "rel": relation_value}
