"""Issue #1039 U2 CALK: curvature-aligned per-item loss weights.

The frozen Phase 1 target, graph and model are untouched. Only the Stage2
graph-coordinate loss is reweighted per item with a diagonal kernel
``w_i = clip(exp(kappa * gamma * z_i), W_MIN, W_MAX)``, normalised so the
weights on valid rows have mean one and stay inside the same bounds.

``c=0`` or ``gamma=0`` is handled by calling the frozen graph loss directly,
so the degenerate path is bitwise identical to Phase 1.
"""
from __future__ import annotations

import math

import numpy as np
import torch

C0 = 1.0
GAMMA = 0.5
Z_CLIP = 2.5
W_MIN = 0.5
W_MAX = 2.0
EPS = 1e-12
BLOCK = 8
RULE_ID = "curvature_alignment.calk.v1"


def is_degenerate(curvatures, gamma: float = GAMMA) -> bool:
    """True when the kernel must collapse to the frozen unweighted loss."""
    c = np.asarray(curvatures, dtype=np.float64)
    return float(np.abs(c).sum()) == 0.0 or float(gamma) == 0.0


def kappa(curvatures) -> float:
    c = np.asarray(curvatures, dtype=np.float64)
    norm = float(np.linalg.norm(c))
    return norm / (norm + C0)


def _block_units(raw, block_scales):
    raw = np.asarray(raw, dtype=np.float64)
    width = raw.shape[1] // BLOCK
    blocks = raw.reshape(raw.shape[0], width, BLOCK)
    return np.linalg.norm(blocks, axis=2) / np.asarray(block_scales, dtype=np.float64)[None, :]


def scores(raw, block_scales, valid):
    """Curvature-atypicality before z-scoring: ||u_i - median_valid(u)||_2."""
    units = _block_units(raw, block_scales)
    valid = np.asarray(valid, dtype=bool)
    median = np.median(units[valid], axis=0) if valid.any() else np.zeros(units.shape[1])
    return np.linalg.norm(units - median[None, :], axis=1)


def robust_z(values, valid):
    values = np.asarray(values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if not valid.any():
        return np.zeros_like(values)
    sample = values[valid]
    center = float(np.median(sample))
    q25, q75 = np.percentile(sample, [25.0, 75.0])
    scale = (float(q75) - float(q25)) / 1.349
    z = np.clip((values - center) / (scale + EPS), -Z_CLIP, Z_CLIP)
    z[~valid] = 0.0
    return z


def _clipped_kernel(raw_weights):
    return np.clip(raw_weights, W_MIN, W_MAX)


def _normalising_scale(clipped, valid):
    """Solve mean_valid(clip(s * clipped, W_MIN, W_MAX)) == 1."""
    sample = np.asarray(clipped, dtype=np.float64)[np.asarray(valid, dtype=bool)]
    if sample.size == 0:
        return 1.0
    if abs(float(sample.mean()) - 1.0) <= 1e-15:
        return 1.0

    def mean_at(scale):
        return float(np.clip(scale * sample, W_MIN, W_MAX).mean())

    lo, hi = 1e-9, 1e9
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if mean_at(mid) < 1.0:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def weights_from_arrays(raw, curvatures, block_scales, valid, gamma: float = GAMMA):
    """Return (w, degenerate). Degenerate rows are all exactly 1.0."""
    valid = np.asarray(valid, dtype=bool)
    if is_degenerate(curvatures, gamma):
        return np.ones(len(valid), dtype=np.float64), True
    z = robust_z(scores(raw, block_scales, valid), valid)
    raw_w = np.exp(kappa(curvatures) * float(gamma) * z)
    clipped = _clipped_kernel(raw_w)
    scale = _normalising_scale(clipped, valid)
    w = np.clip(scale * clipped, W_MIN, W_MAX)
    w[~valid] = 1.0
    return w, False


def weights(calibration: dict, gamma: float = GAMMA):
    return weights_from_arrays(calibration["raw"], calibration["curvatures"],
                               calibration["block_scales"], calibration["valid"], gamma)


def weights_tensor(calibration: dict, device, gamma: float = GAMMA):
    w, degenerate = weights(calibration, gamma)
    return None if degenerate else torch.from_numpy(w).to(device)


def torch_weights(raw, curvatures, block_scales, valid, *, gamma: float = GAMMA, stats=None):
    """Differentiable pre-normalisation kernel, used for gradcheck.

    The medians are calibration constants and are detached; the gradient flows
    through the block norms and through kappa(c).
    """
    raw = torch.as_tensor(raw, dtype=torch.float64)
    curvatures = torch.as_tensor(curvatures, dtype=torch.float64)
    block_scales = torch.as_tensor(block_scales, dtype=torch.float64)
    valid = torch.as_tensor(valid, dtype=torch.bool)
    blocks = raw.reshape(raw.shape[0], raw.shape[1] // BLOCK, BLOCK)
    units = torch.linalg.vector_norm(blocks, dim=2) / block_scales.unsqueeze(0)
    if stats is None:
        with torch.no_grad():
            median = units.detach()[valid].median(dim=0).values
            sample = torch.linalg.vector_norm(units.detach() - median, dim=1)[valid]
            center = sample.median()
            scale = (torch.quantile(sample, 0.75) - torch.quantile(sample, 0.25)) / 1.349
    else:
        median, center, scale = stats
    s = torch.linalg.vector_norm(units - median.unsqueeze(0), dim=1)
    z = torch.clamp((s - center) / (scale + EPS), -Z_CLIP, Z_CLIP)
    z = torch.where(valid, z, torch.zeros_like(z))
    norm = torch.linalg.vector_norm(curvatures)
    kappa_t = norm / (norm + C0)
    return torch.clamp(torch.exp(kappa_t * float(gamma) * z), W_MIN, W_MAX)


def weighted_graph_coordinate_loss(head, quantized, target, valid, row_weights=None, *,
                                   weight: float = 1.0, delta: float = 1.0):
    """Per-row Huber loss with a diagonal item kernel; None delegates bitwise."""
    from graphcoord import graph_coordinate_loss

    if row_weights is None:
        return graph_coordinate_loss(head, quantized, target, valid,
                                     weight=weight, delta=delta)
    if float(weight) == 0.0:
        return quantized.sum() * 0.0
    prediction = head(quantized)
    mask = valid.to(dtype=torch.bool)
    if not bool(mask.any()):
        return prediction.sum() * 0.0
    diff = prediction[mask] - target[mask]
    absolute = diff.abs()
    huber = torch.where(absolute <= float(delta), 0.5 * diff * diff, absolute - 0.5 * float(delta))
    per_row = huber.mean(dim=1)
    weights_row = row_weights[mask].to(dtype=per_row.dtype)
    return float(weight) * (per_row * weights_row).sum() / weights_row.sum()
