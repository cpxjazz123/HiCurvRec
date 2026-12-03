"""Issue #539: dual-end energy-preserving constant-curvature autoencoder.

Both the encoder tail (128 -> 32, 4x32) and the decoder head (32 -> 128, 4x8)
are `GyroIsoLinear` maps.  Each end normalises every sample by its own block RMS
and rescales the curved output to the Euclidean output norm, so
``||y - b|| == ||u_euc||`` at both ends for any curvature pair.  The middle
RQLayer (incl. L3 Sinkhorn) and the rigid linear readout remain the #488 path.
Cold start and `c = 0` are the exact `F.linear` path.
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


def per_sample_rms(x: torch.Tensor, parts: int) -> torch.Tensor:
    blocks = x.reshape(x.shape[0], parts, x.shape[1] // parts)
    return torch.sqrt(blocks.pow(2).sum(dim=-1).mean(dim=-1) + RMS_EPS)


class GyroIsoLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, parts: int = 4):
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

    def euclidean_output(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, None)

    def curved_output(self, x: torch.Tensor, curvatures: torch.Tensor) -> torch.Tensor:
        scale = per_sample_rms(x, self.parts)
        x_tilde = x / scale.unsqueeze(-1)
        output = torch.zeros(x.shape[0], self.out_features,
                             device=x.device, dtype=x.dtype)
        for part in range(self.parts):
            block = self.weight[:, part * self.sub_dim:(part + 1) * self.sub_dim]
            w_norm = safe_norm(block)
            w_unit = block / w_norm.clamp_min(TINY).unsqueeze(-1)
            distance = signed_geodesic(
                x_tilde[:, part * self.sub_dim:(part + 1) * self.sub_dim],
                w_unit, curvatures[part])
            output = output + w_norm.unsqueeze(0) * distance
        return scale.unsqueeze(-1) * output

    def forward(self, x: torch.Tensor, curvatures: torch.Tensor | None = None, *,
                cold_curvature: bool = False) -> torch.Tensor:
        if cold_curvature:
            return F.linear(x, self.weight, self.bias)
        source = self.saved_curvatures if curvatures is None else curvatures
        c = source.to(device=x.device, dtype=x.dtype)
        if c.numel() != self.parts:
            raise ValueError("curvature vector does not match the manifold parts")
        u_euc = self.euclidean_output(x)
        u_curv = self.curved_output(x, c)
        ratio = (safe_norm(u_euc) / safe_norm(u_curv).clamp_min(TINY)).unsqueeze(-1)
        return self.bias + ratio * u_curv

    @torch.no_grad()
    def energy_ratio(self, x: torch.Tensor, curvatures: torch.Tensor) -> torch.Tensor:
        u_euc = self.euclidean_output(x)
        y = self.forward(x, curvatures, cold_curvature=False)
        return safe_norm(y - self.bias) / safe_norm(u_euc).clamp_min(TINY)


class GyroIsoEncoder(nn.Module):
    def __init__(self, hidden_sizes: list[int], dropout: float = 0.0):
        super().__init__()
        modules: list[nn.Module] = []
        for input_size, output_size in zip(hidden_sizes[:-2], hidden_sizes[1:-1]):
            modules.extend((nn.Dropout(p=dropout), nn.Linear(input_size, output_size),
                            nn.ReLU()))
        modules.append(GyroIsoLinear(hidden_sizes[-2], hidden_sizes[-1], parts=4))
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


class GyroIsoDecoder(nn.Module):
    """`GyroIsoLinear(32 -> 128)` followed by the frozen Euclidean remainder."""

    def __init__(self, hidden_sizes: list[int], dropout: float = 0.0):
        super().__init__()
        if len(hidden_sizes) < 3:
            raise ValueError("the decoder needs at least two projections")
        self.first = GyroIsoLinear(hidden_sizes[0], hidden_sizes[1], parts=4)
        modules: list[nn.Module] = []
        for input_size, output_size in zip(hidden_sizes[1:-1], hidden_sizes[2:]):
            modules.extend((nn.Dropout(p=dropout), nn.Linear(input_size, output_size),
                            nn.ReLU()))
        if modules:
            modules.pop()
        self.mlp = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor, curvatures: torch.Tensor | None = None, *,
                cold_curvature: bool = False) -> torch.Tensor:
        hidden = F.relu(self.first(x, curvatures, cold_curvature=cold_curvature))
        return self.mlp(hidden)


class CurvBank(nn.Module):
    def __init__(self, cmax: float = CMAX_DEFAULT):
        super().__init__()
        self.cmax = float(cmax)
        self.alpha_enc = nn.Parameter(torch.zeros(4))
        self.alpha_dec = nn.Parameter(torch.zeros(4))

    def curvatures_enc(self) -> torch.Tensor:
        return self.cmax * torch.tanh(self.alpha_enc)

    def curvatures_dec(self) -> torch.Tensor:
        return self.cmax * torch.tanh(self.alpha_dec)

    def zero_enc(self) -> torch.Tensor:
        return torch.zeros_like(self.alpha_enc)

    def zero_dec(self) -> torch.Tensor:
        return torch.zeros_like(self.alpha_dec)


def end_stats(x: torch.Tensor, curvatures: torch.Tensor, tail: GyroIsoLinear) -> dict:
    with torch.no_grad():
        scale = per_sample_rms(x, tail.parts)
        x_tilde = x / scale.unsqueeze(-1)
        blocks = x_tilde.reshape(x_tilde.shape[0], tail.parts, tail.sub_dim)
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
        ratio = tail.energy_ratio(x, curvatures)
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
