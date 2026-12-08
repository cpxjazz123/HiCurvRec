"""Issue #642: learnable H(-c-) x S(+c+) product-manifold quantization."""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F

CMAX = 0.25
EPS = 1e-6
_CURVATURE = (0.0, 0.0)
_LAYER_CURVATURE = ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0))


def set_curvature(c_minus, c_plus) -> None:
    global _CURVATURE
    _CURVATURE = (float(c_minus), float(c_plus))


def get_curvature() -> tuple[float, float]:
    return _CURVATURE


def set_layer_curvature(values) -> None:
    global _LAYER_CURVATURE
    _LAYER_CURVATURE = tuple((float(a), float(b)) for a, b in values)


def get_layer_curvature() -> tuple[tuple[float, float], ...]:
    return _LAYER_CURVATURE


def curvature_from_alpha(alpha_minus: torch.Tensor, alpha_plus: torch.Tensor):
    return (CMAX * torch.tanh(alpha_minus) ** 2, CMAX * torch.tanh(alpha_plus) ** 2)


def _norm(x: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(x, dim=-1, keepdim=True)


def exp_zero(v, kappa):
    n = _norm(v); k = kappa.to(dtype=v.dtype); n2 = n * n
    if bool(torch.abs(k) < EPS):
        return v * (1.0 + k * n2 / 3.0)
    if float(k) < 0.0:
        r = torch.sqrt(-k) * n
        return v * (torch.tanh(torch.clamp(r, max=15.0)) / torch.clamp(r, min=1e-12))
    s = torch.sqrt(k) * n
    s = torch.clamp(s, max=math.pi / 2.0 - 1e-3)
    return v * (torch.tan(s) / torch.clamp(s, min=1e-12))


def log_zero(x, kappa):
    n = _norm(x); k = kappa.to(dtype=x.dtype); n2 = n * n
    if bool(torch.abs(k) < EPS):
        return x * (1.0 - k * n2 / 3.0)
    if float(k) < 0.0:
        r = torch.sqrt(-k) * n
        r = torch.clamp(r, max=1.0 - 1e-5)
        return x * (torch.atanh(r) / torch.clamp(r, min=1e-12))
    s = torch.sqrt(k) * n
    return x * (torch.atan(s) / torch.clamp(s, min=1e-12))


def mobius_add(x, y, kappa):
    k = kappa.to(dtype=x.dtype)
    if bool(torch.abs(k) < EPS):
        return x + y
    xy = (x * y).sum(-1, keepdim=True); x2 = (x * x).sum(-1, keepdim=True); y2 = (y * y).sum(-1, keepdim=True)
    den = 1.0 - 2.0 * k * xy + k * k * x2 * y2
    return ((1.0 - 2.0 * k * xy - k * y2) * x + (1.0 + k * x2) * y) / torch.clamp(den, min=1e-12)


def residual(hat, target, kappa):
    p_hat = exp_zero(hat, kappa); p = exp_zero(target, kappa)
    return log_zero(mobius_add(-p, p_hat, kappa), kappa)


def split(z: torch.Tensor):
    if z.shape[-1] != 32:
        raise ValueError("product manifold expects 32 dimensions")
    return z[..., :16], z[..., 16:]


def distance_sq(a, b, kappa_minus, kappa_plus):
    a_m, a_p = split(a); b_m, b_p = split(b)
    rm = residual(a_m, b_m, kappa_minus); rp = residual(a_p, b_p, kappa_plus)
    return rm.pow(2).sum(-1) + rp.pow(2).sum(-1)


def pairwise_distance(latent: torch.Tensor, codes: torch.Tensor, dim: int = 32, layer_idx: int = 0) -> torch.Tensor:
    if dim != 32:
        return (latent.pow(2).sum(1, keepdim=True) - 2 * latent @ codes.t()
                + codes.pow(2).sum(1, keepdim=True).t())
    c_m, c_p = _LAYER_CURVATURE[int(layer_idx) % len(_LAYER_CURVATURE)]
    if c_m == 0.0 and c_p == 0.0:
        return (latent.pow(2).sum(1, keepdim=True) - 2 * latent @ codes.t()
                + codes.pow(2).sum(1, keepdim=True).t())
    km = torch.tensor(-float(c_m), dtype=latent.dtype, device=latent.device)
    kp = torch.tensor(float(c_p), dtype=latent.dtype, device=latent.device)
    return distance_sq(latent.unsqueeze(1), codes.unsqueeze(0), km, kp)


def product_huber_loss(prediction, target, valid, kappa_minus, kappa_plus, *, delta: float = 1.0):
    valid = valid.to(dtype=torch.bool)
    if not bool(valid.any()):
        return prediction.sum() * 0.0
    p_m, p_p = split(prediction[valid]); t_m, t_p = split(target[valid])
    r = torch.cat((residual(p_m, t_m, kappa_minus), residual(p_p, t_p, kappa_plus)), dim=-1)
    a = r.abs()
    return torch.where(a <= delta, 0.5 * r * r, a - 0.5 * delta).mean()
