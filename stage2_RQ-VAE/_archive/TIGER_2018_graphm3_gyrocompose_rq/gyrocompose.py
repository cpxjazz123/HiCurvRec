"""Issue #542: non-commutative product-manifold gyro composition of RQ codes.

The three hard-quantized level codes are combined on a 4x8 product manifold:

    q_euc = q1 + q2 + q3,    s = per-sample block RMS of q_euc
    a_l   = exp_0^{c}(q_l / s)                   (per block, signed curvature)
    m12   = a1 (+) a2,  m123 = m12 (+) a3        (Möbius gyro-addition)
    u     = s * log_0^{c}(m123)
    q_gyro = ||q_euc|| / ||u|| * u               (exact energy projection)

`c = 0` is the Euclidean addition and the cold path returns ``q_euc`` exactly.
The encoder, RQLayer (incl. L3 Sinkhorn), Euclidean decoder and linear readout are
unchanged; only the composition of the level codes changes.
"""
from __future__ import annotations

import torch
import torch.nn as nn

CMAX_DEFAULT = 0.5
PARTS = 4
BETA = 0.45
EPS_C = 1e-5
TINY = 1e-24
DEN_FLOOR = 1e-4
ATANH_CAP = 1.0 - 1e-5
CURV_LR_MULT = 5.0


def safe_norm(x: torch.Tensor, keepdim: bool = False) -> torch.Tensor:
    return torch.sqrt((x * x).sum(dim=-1, keepdim=keepdim).clamp_min(TINY))


def _sqrt_abs(c: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.abs(c).clamp_min(TINY))


def _blocks(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(x.shape[0], PARTS, x.shape[1] // PARTS)


def per_sample_scale(q_euc: torch.Tensor) -> torch.Tensor:
    blocks = _blocks(q_euc)
    return torch.sqrt(blocks.pow(2).sum(dim=-1).mean(dim=-1) + 1e-12)


def exp_map(v: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """``v`` is (B, 4, sub); ``c`` is (4,)."""
    radius = safe_norm(v, keepdim=True)
    s = _sqrt_abs(c).reshape(1, PARTS, 1)
    sr = (s * radius).clamp_min(TINY)
    neg = torch.tanh(sr) / sr
    r_eff = radius / (1.0 + (s * radius / BETA).pow(4)).pow(0.25)
    pos = torch.tan(s * r_eff) / sr
    zero = 1.0 + c.reshape(1, PARTS, 1) / 3.0 * radius.pow(2)
    factor = torch.where(c.reshape(1, PARTS, 1) < -EPS_C, neg,
                         torch.where(c.reshape(1, PARTS, 1) > EPS_C, pos, zero))
    return factor * v


def log_map(y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    radius = safe_norm(y, keepdim=True)
    s = _sqrt_abs(c).reshape(1, PARTS, 1)
    sr = (s * radius).clamp_min(TINY)
    neg = torch.atanh((s * radius).clamp(max=ATANH_CAP)) / sr
    pos = torch.atan(s * radius) / sr
    zero = 1.0 - c.reshape(1, PARTS, 1) / 3.0 * radius.pow(2)
    factor = torch.where(c.reshape(1, PARTS, 1) < -EPS_C, neg,
                         torch.where(c.reshape(1, PARTS, 1) > EPS_C, pos, zero))
    return factor * y


def mobius(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    c = c.reshape(1, PARTS, 1)
    dot = (a * b).sum(dim=-1, keepdim=True)
    na = a.pow(2).sum(dim=-1, keepdim=True)
    nb = b.pow(2).sum(dim=-1, keepdim=True)
    numerator = (1.0 - 2.0 * c * dot - c * nb) * a + (1.0 + c * na) * b
    denominator = 1.0 - 2.0 * c * dot + c * c * na * nb
    clamped = denominator.clamp_min(DEN_FLOOR)
    return numerator / clamped, denominator


def compose_levels(levels, curvatures: torch.Tensor, *, cold_curvature: bool = False) -> dict:
    q_euc = torch.zeros_like(levels[0])
    for code in levels:
        q_euc = q_euc + code
    if cold_curvature:
        return {"q": q_euc, "q_euc": q_euc, "s": per_sample_scale(q_euc),
                "denominator_min": 1.0, "noncommutative": torch.zeros(
                    q_euc.shape[0], device=q_euc.device)}
    c = curvatures.to(device=q_euc.device, dtype=q_euc.dtype)
    if c.numel() != PARTS:
        raise ValueError("curvature vector does not match the manifold parts")
    scale = per_sample_scale(q_euc)
    a = [exp_map(_blocks(code) / scale.reshape(-1, 1, 1), c) for code in levels]
    m12, den1 = mobius(a[0], a[1], c)
    m123, den2 = mobius(m12, a[2], c)
    u = scale.reshape(-1, 1, 1) * log_map(m123, c)
    u = u.reshape(q_euc.shape)
    ratio = (safe_norm(q_euc) / safe_norm(u).clamp_min(TINY)).unsqueeze(-1)
    q_gyro = ratio * u
    denominator_min = torch.minimum(den1.min(), den2.min())
    deviation = safe_norm(q_gyro - q_euc) / safe_norm(q_euc).clamp_min(TINY)
    return {"q": q_gyro, "q_euc": q_euc, "s": scale,
            "denominator_min": denominator_min,
            "noncommutative": deviation}


class CurvBank(nn.Module):
    def __init__(self, cmax: float = CMAX_DEFAULT):
        super().__init__()
        self.cmax = float(cmax)
        self.alpha = nn.Parameter(torch.zeros(PARTS))

    def curvatures(self) -> torch.Tensor:
        return self.cmax * torch.tanh(self.alpha)

    def zero(self) -> torch.Tensor:
        return torch.zeros_like(self.alpha)


def compose_stats(levels, curvatures: torch.Tensor) -> dict:
    with torch.no_grad():
        result = compose_levels(levels, curvatures, cold_curvature=False)
        normalized = _blocks(result["q_euc"] / result["s"].reshape(-1, 1))
        radius = safe_norm(normalized)
        energy = safe_norm(result["q"]) / safe_norm(result["q_euc"]).clamp_min(TINY)
    return {
        "energy_ratio_mean": float(energy.mean()),
        "energy_ratio_min": float(energy.min()),
        "energy_ratio_max": float(energy.max()),
        "denominator_min": float(result["denominator_min"]),
        "noncommutative_mean": float(result["noncommutative"].mean()),
        "noncommutative_max": float(result["noncommutative"].max()),
        "normalized_radius_mean": float(radius.mean()),
        "normalized_radius_max": float(radius.max()),
    }
