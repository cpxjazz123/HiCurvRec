"""Geometry-Aware Hyperbolic RQ-VAE (GHRQ-VAE) quantizer.

Reference: `reprodce_data/code/GHRQ-VAE` @ 58b7d1ca, `academicodec/quantization/core_vq.py`.
The three pieces the paper makes non-negotiable are kept separate here:

* HRA: the residual update is ``project(mobius_add(-q, r, c), c)`` and the
  aggregate is reverse-nested ``q1 + (q2 + (... + qN))``.  Left-associated
  aggregation is a different (naive) mechanism.
* Gradient routing: per-level codes are detached; one block-level
  :class:`HyperbolicSTE` at the end of the residual stack carries the decoder
  reconstruction gradient back to the encoder.  With ``gradient_correction``
  each residual is detached after its update.
* Selection: hard geodesic ``argmin`` on the Poincare ball, used by both the
  training forward and ``get_indices``.
"""
from __future__ import annotations

import math
import typing as tp

import torch
import torch.nn as nn
import torch.nn.functional as F

MIN_NORM = 1e-15
BOUNDARY_EPS = 1e-5


def mobius_add(x: torch.Tensor, y: torch.Tensor, c: float) -> torch.Tensor:
    x2 = x.pow(2).sum(dim=-1, keepdim=True)
    y2 = y.pow(2).sum(dim=-1, keepdim=True)
    xy = (x * y).sum(dim=-1, keepdim=True)
    num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
    denom = 1 + 2 * c * xy + c ** 2 * x2 * y2
    return num / denom.clamp_min(1e-5)


def mobius_sub(x: torch.Tensor, y: torch.Tensor, c: float) -> torch.Tensor:
    return mobius_add(x, -y, c)


def conformal_factor(x: torch.Tensor, c: float) -> torch.Tensor:
    cx2 = (c * x.pow(2).sum(dim=-1, keepdim=True)).clamp_max(1 - BOUNDARY_EPS)
    return 2.0 / (1.0 - cx2)


def exp_map0(v: torch.Tensor, c: float) -> torch.Tensor:
    sqrt_c = c ** 0.5
    norm = v.norm(dim=-1, keepdim=True)
    scale = torch.tanh(sqrt_c * norm) / (sqrt_c * norm.clamp_min(MIN_NORM))
    return v * scale


def log_map0(y: torch.Tensor, c: float) -> torch.Tensor:
    sqrt_c = c ** 0.5
    norm = y.norm(dim=-1, keepdim=True)
    scale = torch.atanh((sqrt_c * norm).clamp_max(1 - BOUNDARY_EPS)) / (
        sqrt_c * norm.clamp_min(MIN_NORM))
    return y * scale


def project(x: torch.Tensor, c: float, eps: float = BOUNDARY_EPS) -> torch.Tensor:
    max_norm = (1.0 - eps) / (c ** 0.5)
    norm = x.norm(dim=-1, keepdim=True).clamp_min(MIN_NORM)
    return torch.where(norm > max_norm, x * (max_norm / norm), x)


def hyperbolic_distance_sq(x: torch.Tensor, y: torch.Tensor, c: float) -> torch.Tensor:
    diff = mobius_sub(x, y, c)
    norm = diff.norm(dim=-1, keepdim=True).clamp_min(MIN_NORM)
    sqrt_c = c ** 0.5
    arg = (sqrt_c * norm).clamp(min=0.0, max=1.0 - 1e-3)
    return ((2 / sqrt_c) * torch.atanh(arg)).pow(2)


def pairwise_hyperbolic_distance_sq(x: torch.Tensor, y: torch.Tensor,
                                    c: float) -> torch.Tensor:
    x2 = x.pow(2).sum(dim=-1, keepdim=True)
    y2 = y.pow(2).sum(dim=-1, keepdim=True)
    xy = x @ y.t()
    sq_dist = (x2 + y2.t() - 2 * xy).clamp_min(0.0)
    denom = ((1 - c * x2) @ (1 - c * y2).t()).clamp_min(1e-6)
    arg = 1 + 2 * c * sq_dist / denom
    return ((1 / (c ** 0.5)) * torch.acosh(arg.clamp_min(1.0 + 1e-5))).pow(2)


def gyration_transport(x: torch.Tensor, y: torch.Tensor, v: torch.Tensor,
                       c: float) -> torch.Tensor:
    """Stable ``gyr[y, -x] v`` (reference core_vq.py)."""
    diff = y - x
    x_sq = x.pow(2).sum(dim=-1, keepdim=True)
    y_sq = y.pow(2).sum(dim=-1, keepdim=True)
    xw = (x * v).sum(dim=-1, keepdim=True)
    yw = (y * v).sum(dim=-1, keepdim=True)
    diff_w = yw - xw
    x_diff = (x * diff).sum(dim=-1, keepdim=True)
    diff_sq = diff.pow(2).sum(dim=-1, keepdim=True)
    c2 = c * c
    a = -c2 * yw * x_sq - c * xw + 2 * c2 * (x_sq + x_diff) * xw
    b = c2 * xw * y_sq - c * yw
    a_plus_b = a + b
    a_minus_b = c * (1 - c * x_sq) * diff_w - c2 * xw * diff_sq
    num = 0.5 * a_plus_b * diff + 0.5 * a_minus_b * (y + x)
    one_minus_c_x_sq = 1 - c * x_sq
    d = one_minus_c_x_sq.pow(2) - 2 * c * one_minus_c_x_sq * x_diff + c2 * x_sq * diff_sq
    return v + 2 * num / d.clamp_min(1e-15)


def parallel_transport(x: torch.Tensor, y: torch.Tensor, v: torch.Tensor,
                       c: float) -> torch.Tensor:
    gyr = gyration_transport(x, y, v, c)
    ratio = (conformal_factor(x, c) / conformal_factor(y, c)).clamp(min=1e-6)
    return ratio * gyr


class HyperbolicSTE(torch.autograd.Function):
    """Identity forward; d-HSTE transport of the code gradient in backward."""

    @staticmethod
    def forward(ctx, x, q, c, riemannian=False):
        ctx.save_for_backward(x, q)
        ctx.c = c
        ctx.riemannian = riemannian
        return q

    @staticmethod
    def backward(ctx, grad_output):
        x, q = ctx.saved_tensors
        c = ctx.c
        cq2 = (c * q.pow(2).sum(dim=-1, keepdim=True)).clamp_max(1 - BOUNDARY_EPS)
        cx2 = (c * x.pow(2).sum(dim=-1, keepdim=True)).clamp_max(1 - BOUNDARY_EPS)
        lambda_q = 2 / (1 - cq2)
        lambda_x = 2 / (1 - cx2)
        grad_r = grad_output / (lambda_q ** 2)
        grad_x = parallel_transport(q, x, grad_r, c)
        if not ctx.riemannian:
            grad_x = grad_x * (lambda_x ** 2)
        return grad_x, None, None, None


def _kmeans(samples: torch.Tensor, num_clusters: int, c: float,
            iters: int = 10) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference k-means updater: Euclidean cluster mean, then project."""
    n = samples.shape[0]
    if n < num_clusters:
        raise ValueError("cannot initialise more codes than samples")
    perm = torch.randperm(n, device=samples.device)[:num_clusters]
    means = samples[perm].clone()
    bins = torch.zeros(num_clusters, device=samples.device)
    for _ in range(int(iters)):
        dists = -pairwise_hyperbolic_distance_sq(samples, means, c)
        buckets = dists.max(dim=-1).indices
        bins = torch.bincount(buckets, minlength=num_clusters).to(samples.dtype)
        zero = bins == 0
        denominator = bins.masked_fill(zero, 1)
        new_means = torch.zeros_like(means)
        new_means.scatter_add_(0, buckets.unsqueeze(1).expand(-1, samples.shape[1]), samples)
        new_means = project(new_means / denominator.unsqueeze(1), c)
        means = torch.where(zero.unsqueeze(1), means, new_means)
    return means, bins


class GHRQCodebook(nn.Module):
    """One residual level: hard geodesic codebook on the Poincare ball."""

    def __init__(self, dim: int, codebook_size: int, c: float, beta: float):
        super().__init__()
        self.dim = int(dim)
        self.codebook_size = int(codebook_size)
        self.c = float(c)
        self.beta = float(beta)
        self.embed = nn.Parameter(torch.empty(self.codebook_size, self.dim))
        nn.init.kaiming_uniform_(self.embed)
        with torch.no_grad():
            directions = self.embed / self.embed.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            radii = torch.rand(self.codebook_size, 1) * (0.5 / (self.c ** 0.5))
            self.embed.copy_(project(directions * radii, self.c))

    def project_codebook(self) -> torch.Tensor:
        code = project(self.embed, self.c)
        if self.training:
            self.embed.data.copy_(code.detach())
        return code

    def get_code_embs(self) -> torch.Tensor:
        return self.project_codebook()

    def distances(self, x: torch.Tensor) -> torch.Tensor:
        return pairwise_hyperbolic_distance_sq(x, self.get_code_embs(), self.c)

    def indices(self, x: torch.Tensor) -> torch.Tensor:
        return self.distances(x).argmin(dim=-1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, tuple, int]:
        latent = x.reshape(-1, self.dim)
        codes = self.get_code_embs()
        index = pairwise_hyperbolic_distance_sq(latent, codes, self.c).argmin(dim=-1)
        quantized_raw = F.embedding(index, codes).view_as(x)
        quantized = quantized_raw.detach() if self.training else quantized_raw
        unused = int((torch.bincount(index, minlength=self.codebook_size) == 0).sum().item())
        if self.training:
            commitment = hyperbolic_distance_sq(quantized.detach(), x, self.c).mean()
            codebook = hyperbolic_distance_sq(x.detach(), quantized_raw, self.c).mean()
        else:
            commitment = x.new_zeros(())
            codebook = x.new_zeros(())
        return quantized, index.view(x.shape[:-1]), (commitment, codebook), unused

    @torch.no_grad()
    def init_codebook(self, x: torch.Tensor) -> torch.Tensor:
        means, _ = _kmeans(x.reshape(-1, self.dim), self.codebook_size, self.c)
        self.embed.copy_(means)
        flat = x.reshape(-1, self.dim)
        idx = pairwise_hyperbolic_distance_sq(flat, means, self.c).argmin(-1)
        return project(mobius_add(-F.embedding(idx, means), flat, self.c), self.c)


class GHRQResidualVectorQuantizer(nn.Module):
    """HRA residual stack with one block-level d-HSTE (reference RVQ)."""

    def __init__(self, codebook_sizes: tp.Sequence[int], dim: int, c: float = 1.0,
                 beta: float = 0.25, block_hste: bool = True,
                 hste_riemannian: bool = True, gradient_correction: bool = True):
        super().__init__()
        self.c = float(c)
        self.beta = float(beta)
        self.block_hste = bool(block_hste)
        self.hste_riemannian = bool(hste_riemannian)
        self.gradient_correction = bool(gradient_correction)
        self.codebook_num = len(codebook_sizes)
        self.dim = int(dim)
        self.vq_layers = nn.ModuleList([
            GHRQCodebook(self.dim, int(size), self.c, self.beta)
            for size in codebook_sizes
        ])

    def get_codebook(self) -> torch.Tensor:
        return torch.stack([layer.get_code_embs() for layer in self.vq_layers])

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = []
        for layer in self.vq_layers:
            idx = layer.indices(residual.reshape(-1, self.dim)).view(x.shape[:-1])
            out.append(idx)
            q = F.embedding(idx.reshape(-1), layer.get_code_embs()).view_as(x)
            residual = project(mobius_add(-q, residual, self.c), self.c)
        return torch.stack(out, dim=-1)

    def forward(self, x: torch.Tensor, infer_use_sk: bool = False):
        del infer_use_sk  # hard geodesic selection is the only selection rule
        r0 = x
        residual = x
        all_quantized, all_indices, parts = [], [], []
        unused_total = 0
        for layer in self.vq_layers:
            quantized, idx, part, unused = layer(residual)
            all_quantized.append(quantized)
            all_indices.append(idx)
            parts.append(part)
            unused_total += unused
            residual = project(mobius_add(-quantized, residual, self.c), self.c)
            if self.training and self.gradient_correction:
                residual = residual.detach()

        # Reverse-nested HRA: q1 + (q2 + (... + qN)).  Left association is
        # deliberately not used; the paper's telescoping identity depends on it.
        quantized_out = all_quantized[-1]
        for q in reversed(all_quantized[:-1]):
            quantized_out = project(mobius_add(q, quantized_out, self.c), self.c)

        if self.training and self.block_hste:
            # The only block-level route from the decoder reconstruction to r0.
            quantized_out = HyperbolicSTE.apply(
                r0, quantized_out, self.c, self.hste_riemannian)

        tokens = torch.stack(all_indices, dim=-1)
        return quantized_out, parts, unused_total, tokens

    @torch.no_grad()
    def init_codebook(self, x: torch.Tensor) -> None:
        residual = x
        for layer in self.vq_layers:
            residual = layer.init_codebook(residual)
