"""Issue #524: energy-preserving involutive constant-curvature product chart.

``psi_c`` is the radial profile of the product chart.  Positive curvature uses
``sinh(a rho)/s``; negative curvature is its exact inverse
``arsinh(s rho)/a``; both switch to a C^1 tangent line beyond ``RHO_CAP``.
``|c| <= 1e-6`` uses the Taylor branch.  ``CurvChart`` normalises every part by
the energy ratio on a frozen reference grid, so ``f_c^{-1} f_c = id`` and the
mean-square energy is exactly preserved.  The alpha parameters live inside the
module so DDP synchronises them natively.
"""
from __future__ import annotations

import torch
import torch.nn as nn

CMAX = 0.5
PARTS = 4
SUB_DIM = 8
DIM = PARTS * SUB_DIM
RHO_CAP = 3.0
EPS = 1e-8
GRID = 64
QUAD = 1024
TINY = 1e-6
TAYLOR_C = 1e-6


def psi(c: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
    """Radial profile for one signed curvature (broadcastable)."""
    c = torch.as_tensor(c, dtype=rho.dtype, device=rho.device)
    abs_c = torch.abs(c)
    s = torch.sqrt(abs_c.clamp_min(EPS))
    a = torch.asinh(s)
    sinh_cap = torch.sinh(a * RHO_CAP) / s
    cosh_cap = torch.cosh(a * RHO_CAP)
    m_cap = a * cosh_cap / s
    taylor = rho * (1.0 + (c / 6.0) * (rho * rho - 1.0))
    taylor_slope = 1.0 + (c / 6.0) * (3.0 * RHO_CAP * RHO_CAP - 1.0)
    y_taylor = RHO_CAP * (1.0 + (c / 6.0) * (RHO_CAP * RHO_CAP - 1.0))
    taylor = torch.where(rho > RHO_CAP,
                         y_taylor + taylor_slope * (rho - RHO_CAP), taylor)
    # The cap branch is linear, so evaluate sinh only on the bounded domain:
    # an unclamped sinh at rho ~ 1e4 overflows and its 0-weighted backward is NaN.
    rho_pos = rho.clamp(max=RHO_CAP)
    positive = torch.sinh(a * rho_pos) / s
    positive = torch.where(rho > RHO_CAP,
                           sinh_cap + m_cap * (rho - RHO_CAP), positive)
    negative = torch.asinh(s * rho) / a
    negative = torch.where(rho > sinh_cap,
                           RHO_CAP + (rho - sinh_cap) / m_cap, negative)
    out = torch.where(abs_c <= TAYLOR_C, taylor,
                      torch.where(c > 0, positive, negative))
    return out


def psi_reference(c: float, rho: float) -> float:
    """Scalar reference; independent of the tensor implementation."""
    import math
    abs_c = abs(c)
    if abs_c <= 1e-6:
        if rho <= RHO_CAP:
            return rho * (1.0 + c / 6.0 * (rho * rho - 1.0))
        y = RHO_CAP * (1.0 + c / 6.0 * (RHO_CAP * RHO_CAP - 1.0))
        m = 1.0 + c / 6.0 * (3.0 * RHO_CAP * RHO_CAP - 1.0)
        return y + m * (rho - RHO_CAP)
    s = math.sqrt(abs_c)
    a = math.asinh(s)
    y_cap = math.sinh(a * RHO_CAP) / s
    m_cap = a * math.cosh(a * RHO_CAP) / s
    if c > 0:
        if rho <= RHO_CAP:
            return math.sinh(a * rho) / s
        return y_cap + m_cap * (rho - RHO_CAP)
    if rho <= y_cap:
        return math.asinh(s * rho) / a
    return RHO_CAP + (rho - y_cap) / m_cap


def apply_radial(v: torch.Tensor, c: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
    """Apply the radial chart to the four 8-dim parts of ``v`` (B, 32).

    ``radius`` is the fixed-point scale ``r_*`` of each part: rho = ||v_k||/r_*
    is the dimensionless argument of ``psi`` and the output norm is r_* psi(rho).
    Omitting this division was the #524 defect.
    """
    out = torch.empty_like(v)
    for part in range(PARTS):
        block = v[:, part * SUB_DIM:(part + 1) * SUB_DIM].to(torch.float64)
        norm = torch.linalg.vector_norm(block, dim=-1, keepdim=True)
        r_star = radius[part].to(torch.float64).clamp_min(EPS)
        rho = norm / r_star
        scale = psi(c[part].to(torch.float64), rho) / rho.clamp_min(EPS)
        out[:, part * SUB_DIM:(part + 1) * SUB_DIM] = (block * scale).to(v.dtype)
    return out


def _scale_at(scale, part: int, like: torch.Tensor) -> torch.Tensor:
    if torch.is_tensor(scale):
        return scale[part].to(like.dtype).to(like.device)
    return torch.as_tensor(float(scale), dtype=like.dtype, device=like.device)


def apply_radial_scaled(v: torch.Tensor, c: torch.Tensor, radius: torch.Tensor,
                        pre_scale, post_scale) -> torch.Tensor:
    """Radial chart with per-part pre/post scalars in one float64 pass."""
    out = torch.empty_like(v)
    for part in range(PARTS):
        block = v[:, part * SUB_DIM:(part + 1) * SUB_DIM].to(torch.float64)
        block = block * _scale_at(pre_scale, part, block).to(torch.float64)
        norm = torch.linalg.vector_norm(block, dim=-1, keepdim=True)
        r_star = radius[part].to(torch.float64).clamp_min(EPS)
        rho = norm / r_star
        factor = (psi(c[part].to(torch.float64), rho) / rho.clamp_min(EPS)
                  * _scale_at(post_scale, part, block).to(torch.float64))
        out[:, part * SUB_DIM:(part + 1) * SUB_DIM] = (block * factor).to(v.dtype)
    return out


def scale_parts(v: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(v)
    for part in range(PARTS):
        out[:, part * SUB_DIM:(part + 1) * SUB_DIM] = (
            v[:, part * SUB_DIM:(part + 1) * SUB_DIM] * scales[part])
    return out


def energy_ratio(c: torch.Tensor, radius: torch.Tensor, grid: torch.Tensor,
                 base: torch.Tensor) -> torch.Tensor:
    """gamma(c) = sqrt(mean_i (r* psi(q_i/r))^2 / E0), differentiable in c."""
    ratios = []
    for part in range(PARTS):
        # Transform by a unit-free ratio so c=0 is exactly 1.0 bitwise.
        t = grid[part] / radius[part]
        ratio = psi(c[part], t) / t.clamp_min(EPS)
        transformed = grid[part] * ratio
        ratios.append(torch.sqrt((transformed * transformed).mean() / base[part]))
    return torch.stack(ratios)


class CurvChart(nn.Module):
    def __init__(self, cmax: float = CMAX):
        super().__init__()
        self.cmax = float(cmax)
        self.alpha = nn.Parameter(torch.zeros(PARTS))
        self.enabled = False
        self.register_buffer("radius_h", torch.ones(PARTS))
        self.register_buffer("grid_h", torch.zeros(PARTS, GRID))
        self.register_buffer("base_h", torch.ones(PARTS))
        self.register_buffer("quad_h", torch.zeros(PARTS, QUAD))
        self.register_buffer("base_q_h", torch.ones(PARTS))
        self.register_buffer("radius_y", torch.ones(PARTS))
        self.register_buffer("grid_y", torch.zeros(PARTS, GRID))
        self.register_buffer("base_y", torch.ones(PARTS))
        self.register_buffer("quad_y", torch.zeros(PARTS, QUAD))
        self.register_buffer("base_q_y", torch.ones(PARTS))
        self.register_buffer("calibrated", torch.zeros(1, dtype=torch.bool))

    def curvatures(self) -> torch.Tensor:
        return self.cmax * torch.tanh(self.alpha)

    def _calibrate(self, values: torch.Tensor, prefix: str) -> None:
        if values.shape[1] != DIM:
            raise ValueError("calibration expects 32-dim vectors")
        radius = torch.empty(PARTS, dtype=torch.float64, device=values.device)
        grid = torch.empty(PARTS, GRID, dtype=torch.float64, device=values.device)
        quad = torch.empty(PARTS, QUAD, dtype=torch.float64, device=values.device)
        for part in range(PARTS):
            block = values[:, part * SUB_DIM:(part + 1) * SUB_DIM].to(torch.float64)
            r = torch.linalg.vector_norm(block, dim=-1)
            radius[part] = torch.median(r).clamp_min(EPS)
            coarse = ((torch.arange(GRID, dtype=torch.float64,
                                    device=values.device) + 0.5) / GRID)
            fine = ((torch.arange(QUAD, dtype=torch.float64,
                                  device=values.device) + 0.5) / QUAD)
            grid[part] = torch.quantile(r, coarse)
            quad[part] = torch.quantile(r, fine)
        setattr(self, "radius_" + prefix, radius.to(torch.float32))
        setattr(self, "grid_" + prefix, grid.to(torch.float32))
        setattr(self, "quad_" + prefix, quad.to(torch.float32))
        stored_grid = getattr(self, "grid_" + prefix)
        base = (stored_grid * stored_grid).mean(dim=1)
        setattr(self, "base_" + prefix, base.to(torch.float32))
        stored_quad = getattr(self, "quad_" + prefix)
        base_q = (stored_quad * stored_quad).mean(dim=1)
        setattr(self, "base_q_" + prefix, base_q.to(torch.float32))

    @torch.no_grad()
    def calibrate_latent(self, encoded: torch.Tensor) -> dict:
        self._calibrate(encoded, "h")
        return {"radius_h": self.radius_h.tolist(), "base_h": self.base_h.tolist()}

    @torch.no_grad()
    def calibrate_target(self, target: torch.Tensor, valid: torch.Tensor) -> dict:
        self._calibrate(target[valid.to(torch.bool)], "y")
        return {"radius_y": self.radius_y.tolist(), "base_y": self.base_y.tolist()}

    def gamma_latent(self, c: torch.Tensor | None = None) -> torch.Tensor:
        c = self.curvatures() if c is None else c
        return energy_ratio(c, self.radius_h, self.quad_h, self.base_q_h)

    def gamma_target(self, c: torch.Tensor | None = None) -> torch.Tensor:
        c = self.curvatures() if c is None else c
        return energy_ratio(c, self.radius_y, self.quad_y, self.base_q_y)

    def forward_latent(self, encoded: torch.Tensor,
                       c: torch.Tensor | None = None) -> torch.Tensor:
        if not self.enabled:
            return encoded
        c = self.curvatures() if c is None else c
        gamma = self.gamma_latent(c)
        return apply_radial_scaled(encoded, c, self.radius_h, 1.0, 1.0 / gamma)

    def inverse_latent(self, quantized: torch.Tensor,
                       c: torch.Tensor | None = None) -> torch.Tensor:
        if not self.enabled:
            return quantized
        c = self.curvatures() if c is None else c
        gamma = self.gamma_latent(c)
        return apply_radial_scaled(quantized, -c, self.radius_h, gamma, 1.0)

    def forward_target(self, target: torch.Tensor,
                       c: torch.Tensor | None = None) -> torch.Tensor:
        if not self.enabled:
            return target
        c = self.curvatures() if c is None else c
        gamma = self.gamma_target(c)
        return apply_radial_scaled(target, c, self.radius_y, 1.0, 1.0 / gamma)

    def calibration_buffers(self) -> dict[str, torch.Tensor]:
        return {
            "radius_h": self.radius_h, "grid_h": self.grid_h, "base_h": self.base_h,
            "quad_h": self.quad_h, "base_q_h": self.base_q_h,
            "radius_y": self.radius_y, "grid_y": self.grid_y, "base_y": self.base_y,
            "quad_y": self.quad_y, "base_q_y": self.base_q_y,
        }

    def latent_buffers(self) -> dict[str, torch.Tensor]:
        return {"radius_h": self.radius_h, "grid_h": self.grid_h, "base_h": self.base_h,
                "quad_h": self.quad_h, "base_q_h": self.base_q_h}
