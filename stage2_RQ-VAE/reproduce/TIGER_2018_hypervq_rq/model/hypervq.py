"""HyperVQ: MLR-based vector quantization in the Poincaré ball.

Paper: arXiv:2403.13015 (TMLR), Sections 3.1 and 4, equations (1)--(9) and
Algorithm 1.  There is no official repository, so the implementation is a
direct transcription of the closed forms:

* Euclidean encoder output -> ``exp_0^c`` with the safe boundary projection
  (Eqs. 1 and 8);
* one unidirectional hyperbolic MLR per code, parameterised only by the
  tangent normal ``a_k`` and scalar bias ``r_k`` (Eqs. 4--6);
* training Gumbel-Softmax / eval argmax, and the representative point
  ``z_q = r_k [a_k]`` (Eq. 9).

The paper does not publish its temperature schedule values.  This tree uses a
fixed ``tau = 1.0`` (standard Gumbel-Softmax), so the mechanism has no tuned
temperature constant.
"""
from __future__ import annotations

import math

import torch
import torch.distributed as distributed
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans

from losses.codebook import codebook_loss
from losses.commitment import commitment_loss

CURVATURE = 1.0
SAFE_EPS = 1e-5
GUMBEL_TAU = 1.0
_MIN_NORM = 1e-8


def exp_map_zero(v: torch.Tensor, c: float = CURVATURE) -> torch.Tensor:
    """``exp_0^c(v)`` (Eq. 1) with a finite value at the origin."""
    root = math.sqrt(float(c))
    norm = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    scale = torch.where(
        norm > _MIN_NORM,
        torch.tanh(root * norm) / (root * norm.clamp_min(_MIN_NORM)),
        torch.ones_like(norm),
    )
    return v * scale


def log_map_zero(y: torch.Tensor, c: float = CURVATURE) -> torch.Tensor:
    """``log_0^c(y)`` (Eq. 2) with a finite value at the origin."""
    root = math.sqrt(float(c))
    norm = torch.linalg.vector_norm(y, dim=-1, keepdim=True)
    scale = torch.where(
        norm > _MIN_NORM,
        torch.atanh((root * norm).clamp(max=1.0 - 1e-7)) / (root * norm.clamp_min(_MIN_NORM)),
        torch.ones_like(norm),
    )
    return y * scale


def mobius_add(x: torch.Tensor, y: torch.Tensor, c: float = CURVATURE) -> torch.Tensor:
    """Poincaré Möbius addition ``x ⊕_c y`` for row vectors."""
    c = float(c)
    x2 = (x * x).sum(-1, keepdim=True)
    y2 = (y * y).sum(-1, keepdim=True)
    xy = (x * y).sum(-1, keepdim=True)
    denominator = 1.0 + 2.0 * c * xy + c * c * x2 * y2
    numerator = (1.0 + 2.0 * c * xy + c * y2) * x + (1.0 - c * x2) * y
    return numerator / denominator.clamp_min(_MIN_NORM)


def safe_project(point: torch.Tensor, c: float = CURVATURE,
                 eps: float = SAFE_EPS) -> torch.Tensor:
    """Eq. 8: rescale a point whose norm exceeds ``(1-eps)/sqrt(c)``."""
    root = math.sqrt(float(c))
    limit = (1.0 - float(eps)) / root
    norm = torch.linalg.vector_norm(point, dim=-1, keepdim=True)
    scale = torch.where(norm > limit, limit / norm.clamp_min(_MIN_NORM),
                        torch.ones_like(norm))
    return point * scale


def unidirectional_mlr_logits(z_h: torch.Tensor, a: torch.Tensor,
                              r: torch.Tensor, c: float = CURVATURE) -> torch.Tensor:
    """Eqs. (4)--(6): one logit per code for every row of ``z_h``.

    ``q_k = exp_0^c(r_k [a_k])`` and

        v_k = sign(< -q_k ⊕_c z_h, a_k >) * ||a_k|| * d_c(z_h, H^c_{a_k,r_k})

    with the closed-form Poincaré distance to the unidirectional hyperplane

        d_c = (1/sqrt(c)) asinh( 2 sqrt(c) |< -q_k ⊕_c z_h, a_k >|
                                 / ((1 - c ||-q_k ⊕_c z_h||^2) ||a_k||) ).

    At ``c -> 0`` the identity ``asinh(2u/(1-u^2)) = 2 atanh(u)`` makes this
    reduce to the Euclidean distance to the hyperplane.  The zero-curvature
    degenerate case is therefore exact rather than an extra branch.
    """
    c = float(c)
    root = math.sqrt(c)
    norm_a = torch.linalg.vector_norm(a, dim=-1, keepdim=True).clamp_min(_MIN_NORM)
    unit = a / norm_a
    q = exp_map_zero(r.unsqueeze(-1) * unit, c)
    shifted = mobius_add(-q.unsqueeze(0), z_h.unsqueeze(1), c)
    dot = (shifted * unit.unsqueeze(0)).sum(-1)
    norm2 = (shifted * shifted).sum(-1)
    denominator = (1.0 - c * norm2).clamp_min(_MIN_NORM) * norm_a.squeeze(-1)
    argument = 2.0 * root * dot.abs() / denominator
    distance = torch.asinh(argument) / root
    return torch.sign(dot) * norm_a.squeeze(-1) * distance


def gumbel_softmax_st(logits: torch.Tensor, tau: float = GUMBEL_TAU,
                      noise: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Hard Gumbel-Softmax with the straight-through ``y_hard - y_soft.detach() + y_soft``.

    ``noise`` is injectable so the same-noise numeric/gradient comparison can be
    reproduced without touching global RNG state.
    """
    if noise is None:
        uniform = torch.rand_like(logits).clamp_min(1e-20)
        noise = -torch.log(-torch.log(uniform))
    probabilities = F.softmax((logits + noise) / float(tau), dim=-1)
    indices = probabilities.argmax(dim=-1)
    hard = F.one_hot(indices, logits.shape[-1]).to(probabilities.dtype)
    return hard - probabilities.detach() + probabilities, indices


class HyperVQLayer(nn.Module):
    """One HyperVQ level: ``(a_k, r_k)`` parameters, no separate embedding matrix."""

    def __init__(self, codebook_size: int, codebook_dim: int, beta: float = 0.25,
                 distance=None, curvature: float = CURVATURE,
                 tau: float = GUMBEL_TAU):
        super().__init__()
        # ``distance`` is accepted only because RQLayer hands every level one;
        # HyperVQ's metric is the closed-form Poincaré distance and never uses it.
        del distance
        self.dim = int(codebook_dim)
        self.n_embed = int(codebook_size)
        self.beta = float(beta)
        self.curvature = float(curvature)
        self.tau = float(tau)
        self.a = nn.Parameter(torch.randn(self.n_embed, self.dim))
        self.r = nn.Parameter(torch.full((self.n_embed,), 0.1))
        with torch.no_grad():
            self.a.copy_(self.a / self.a.norm(dim=-1, keepdim=True).clamp_min(_MIN_NORM))

    def code_vectors(self) -> torch.Tensor:
        """Eq. 9 in the Euclidean tangent space: ``r_k [a_k]``."""
        norm_a = self.a.norm(dim=-1, keepdim=True).clamp_min(_MIN_NORM)
        return self.r.unsqueeze(-1) * (self.a / norm_a)

    def forward(self, x: torch.Tensor, infer_use_sk: bool = False,
                *, gumbel_noise: torch.Tensor | None = None):
        del infer_use_sk
        latent = x.view(-1, self.dim)
        z_h = safe_project(exp_map_zero(latent, self.curvature), self.curvature)
        logits = unidirectional_mlr_logits(z_h, self.a, self.r, self.curvature)
        if self.training:
            weights, indices = gumbel_softmax_st(logits, self.tau, gumbel_noise)
        else:
            indices = logits.argmax(dim=-1)
            weights = F.one_hot(indices, self.n_embed).to(logits.dtype)
        quantized = weights @ self.code_vectors()
        onehot = F.one_hot(indices, self.n_embed)
        used = onehot.sum(0)
        if (distributed.is_initialized() and not getattr(self, "_skip_ddp_reduce", False)):
            distributed.all_reduce(used, op=distributed.ReduceOp.SUM)
        unused = int((used == 0).sum().item())
        parts = (commitment_loss(latent, quantized), codebook_loss(latent, quantized))
        return (quantized.view(x.shape), parts, unused,
                indices.view(*x.shape[:-1]))

    @torch.no_grad()
    def init_codebook(self, x: torch.Tensor, device: torch.device) -> torch.Tensor:
        """KMeans on the residual, then ``r_k = ||centre_k||``, ``a_k = centre_k/||centre_k||``.

        This initialises ``z_q = r_k [a_k]`` exactly at the KMeans centroids, the
        same geometric initialisation the Euclidean RQ levels get.  The paper does
        not specify a VQ initialisation; the adaptation is recorded in the issue
        evidence.
        """
        points = x.detach().cpu().numpy()
        kmeans = KMeans(n_clusters=self.n_embed, n_init="auto").fit(points)
        centres = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32, device=device)
        if distributed.is_initialized():
            distributed.broadcast(centres, 0)
        norms = centres.norm(dim=-1, keepdim=True)
        unit = centres / norms.clamp_min(_MIN_NORM)
        zero = norms.squeeze(-1) <= _MIN_NORM
        if zero.any():
            unit[zero] = self.a[zero].detach()
        self.a.copy_(unit)
        self.r.copy_(norms.squeeze(-1))
        assigned = torch.cdist(x, self.code_vectors()).argmin(dim=-1)
        return x - self.code_vectors()[assigned]
