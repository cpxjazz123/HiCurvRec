"""Issue #538: energy-preserving per-sample normalised curvature encoder tail.

Only the final encoder projection ``128 -> 32`` differs from #488:

    s_i      = sqrt(mean_k ||h_i^(k)||^2 + 1e-12)      (per sample)
    h~       = h / s_i                                 (per-sample blocks)
    u_euc    = h W^T
    u_curv   = s_i * sum_k ||w_k|| d_{c_k}(h~_k, w_hat_k)
    z        = b + (||u_euc|| / ||u_curv||) u_curv

The per-sample normalisation removes the frozen-tau drift of #537 and the exact
norm rescaling keeps ``||z - b|| == ||u_euc||`` for every curvature, so the
curved map cannot expand the latent out of the three-level codebook hull.
``c = 0`` or the cold phase is the exact ``F.linear`` path.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

CMAX_DEFAULT = 0.5
EPS0 = 1e-5
MU_EPS = 1e-6
BETA = 1.35
TINY = 1e-24
RMS_EPS = 1e-12
PARTS = 4
HUBER_DELTA = 1.0
CURV_LR_MULT = 5.0
SPLIT_U = 15.0


def safe_norm(x: torch.Tensor, keepdim: bool = False) -> torch.Tensor:
    return torch.sqrt((x * x).sum(dim=-1, keepdim=keepdim).clamp_min(TINY))


def _sqrt_abs(c: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.abs(c).clamp_min(TINY))


def spherical_radius(radius: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return radius / (1.0 + (s * radius / BETA).pow(4)).pow(0.25)


def signed_geodesic(z_bar: torch.Tensor, w_unit: torch.Tensor,
                    c: torch.Tensor) -> torch.Tensor:
    radius = safe_norm(z_bar, keepdim=True)
    w_norm = safe_norm(w_unit).unsqueeze(0)
    dot = z_bar @ w_unit.t()
    mu = dot / (radius * w_norm).clamp_min(TINY)
    mu = torch.where(radius > 1e-12, mu, torch.zeros_like(mu))
    mu = mu.clamp(-1.0 + MU_EPS, 1.0 - MU_EPS)
    s = _sqrt_abs(c)
    u = s * radius
    taylor = radius * mu - (c / 6.0) * radius.pow(3) * mu * (1.0 - mu * mu)
    u_small = u.clamp(max=SPLIT_U)
    small = torch.asinh(torch.sinh(u_small) * mu) / s
    u_large = u.clamp(min=SPLIT_U)
    t = torch.exp(-2.0 * u_large)
    abs_mu = mu.abs()
    root = torch.sqrt(abs_mu * abs_mu * (1.0 - t) * (1.0 - t) + 4.0 * t)
    large = torch.sign(mu) * (u_large + torch.log((abs_mu * (1.0 - t) + root) * 0.5)) / s
    negative = torch.where(u > SPLIT_U, large, small)
    r_eff = spherical_radius(radius, s)
    positive = torch.asin(torch.sin(s * r_eff) * mu) / s
    return torch.where(c < -EPS0, negative,
                       torch.where(c > EPS0, positive, taylor))


def per_sample_rms(h: torch.Tensor, parts: int = PARTS) -> torch.Tensor:
    blocks = h.reshape(h.shape[0], parts, h.shape[1] // parts)
    return torch.sqrt(blocks.pow(2).sum(dim=-1).mean(dim=-1) + RMS_EPS)


class GyroIsoLinear(nn.Module):
    """Energy-preserving 4-part signed constant-curvature projection."""

    def __init__(self, in_features: int, out_features: int, parts: int = PARTS):
        super().__init__()
        if int(in_features) % int(parts) != 0:
            raise ValueError("GyroIsoLinear needs an input divisible by parts")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.parts = int(parts)
        self.sub_dim = self.in_features // self.parts
        self.weight = nn.Parameter(torch.empty(self.out_features, self.in_features))
        self.bias = nn.Parameter(torch.empty(self.out_features))
        self.register_buffer("saved_curvatures", torch.zeros(self.parts))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        bound = 1.0 / math.sqrt(self.in_features) if self.in_features > 0 else 0.0
        nn.init.uniform_(self.bias, -bound, bound)

    def euclidean_output(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear(h, self.weight, None)

    def curved_output(self, h: torch.Tensor, curvatures: torch.Tensor) -> torch.Tensor:
        scale = per_sample_rms(h, self.parts)
        h_tilde = h / scale.unsqueeze(-1)
        output = torch.zeros(h.shape[0], self.out_features,
                             device=h.device, dtype=h.dtype)
        for part in range(self.parts):
            block = self.weight[:, part * self.sub_dim:(part + 1) * self.sub_dim]
            w_norm = safe_norm(block)
            w_unit = block / w_norm.clamp_min(TINY).unsqueeze(-1)
            distance = signed_geodesic(
                h_tilde[:, part * self.sub_dim:(part + 1) * self.sub_dim],
                w_unit, curvatures[part])
            output = output + w_norm.unsqueeze(0) * distance
        return scale.unsqueeze(-1) * output

    def forward(self, h: torch.Tensor, curvatures: torch.Tensor | None = None, *,
                cold_curvature: bool = False) -> torch.Tensor:
        if cold_curvature:
            return F.linear(h, self.weight, self.bias)
        source = self.saved_curvatures if curvatures is None else curvatures
        c = source.to(device=h.device, dtype=h.dtype)
        if c.numel() != self.parts:
            raise ValueError("curvature vector does not match the manifold parts")
        u_euc = self.euclidean_output(h)
        u_curv = self.curved_output(h, c)
        ratio = (safe_norm(u_euc) / safe_norm(u_curv).clamp_min(TINY)).unsqueeze(-1)
        return self.bias + ratio * u_curv

    @torch.no_grad()
    def energy_ratio(self, h: torch.Tensor, curvatures: torch.Tensor) -> torch.Tensor:
        """Achieved ``||z - b|| / ||u_euc||``; equals 1 by construction."""
        u_euc = self.euclidean_output(h)
        z = self.forward(h, curvatures, cold_curvature=False)
        return safe_norm(z - self.bias) / safe_norm(u_euc).clamp_min(TINY)


class GyroEncoder(nn.Module):
    def __init__(self, hidden_sizes: list[int], dropout: float = 0.0,
                 parts: int = PARTS):
        super().__init__()
        modules: list[nn.Module] = []
        for input_size, output_size in zip(hidden_sizes[:-2], hidden_sizes[1:-1]):
            modules.extend((nn.Dropout(p=dropout), nn.Linear(input_size, output_size),
                            nn.ReLU()))
        modules.append(GyroIsoLinear(hidden_sizes[-2], hidden_sizes[-1], parts=parts))
        self.mlp = nn.Sequential(*modules)
        self.hidden_dim = int(hidden_sizes[-2])

    @property
    def tail(self) -> "GyroIsoLinear":
        return self.mlp[-1]

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        hidden = x
        for layer in self.mlp[:-1]:
            hidden = layer(hidden)
        return hidden

    def forward(self, x: torch.Tensor, curvatures: torch.Tensor | None = None, *,
                cold_curvature: bool = False) -> torch.Tensor:
        return self.tail(self.forward_features(x), curvatures,
                         cold_curvature=cold_curvature)


class CurvBank(nn.Module):
    def __init__(self, cmax: float = CMAX_DEFAULT):
        super().__init__()
        self.cmax = float(cmax)
        self.alpha = nn.Parameter(torch.zeros(PARTS))

    def curvatures(self) -> torch.Tensor:
        return self.cmax * torch.tanh(self.alpha)

    def zero(self) -> torch.Tensor:
        return torch.zeros_like(self.alpha)


def normalization_stats(h: torch.Tensor, curvatures: torch.Tensor,
                        tail: GyroIsoLinear) -> dict:
    with torch.no_grad():
        scale = per_sample_rms(h, tail.parts)
        h_tilde = h / scale.unsqueeze(-1)
        blocks = h_tilde.reshape(h_tilde.shape[0], tail.parts, tail.sub_dim)
        part_norms = safe_norm(blocks)
        radius_rms = torch.sqrt(blocks.pow(2).sum(-1).mean(-1))
        angles = []
        for part in range(tail.parts):
            s = _sqrt_abs(curvatures[part])
            c = curvatures[part]
            r = part_norms[:, part]
            r_eff = spherical_radius(r, s)
            angle = torch.where(c < -EPS0, s * r,
                                torch.where(c > EPS0, s * r_eff, s * r))
            angles.append([float(angle.mean()), float(angle.max())])
        ratio = tail.energy_ratio(h, curvatures)
    return {
        "radius_rms_mean": float(radius_rms.mean()),
        "radius_rms_max": float(radius_rms.max()),
        "part_norm_mean": [float(part_norms[:, part].mean()) for part in range(tail.parts)],
        "part_norm_max": float(part_norms.max()),
        "angle_mean": [a[0] for a in angles],
        "angle_max": [a[1] for a in angles],
        "energy_ratio_mean": float(ratio.mean()),
        "energy_ratio_min": float(ratio.min()),
        "energy_ratio_max": float(ratio.max()),
    }
