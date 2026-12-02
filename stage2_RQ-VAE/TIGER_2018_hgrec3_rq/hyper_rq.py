"""Issue #354 group 4 / #473: HG-Rec hyperbolic residual quantisation in the Poincare ball.

The encoder output is mapped to the ball with exp0; distances are the Poincare
metric with curvature c; the codeword combination and the residual update use the
Moebius operations (the paper's ball algebra):

    exp_0(v) = tanh(sqrt(c)||v||) v / (sqrt(c)||v||)
    x (+) y = ((1 + 2c<x,y> + c||y||^2) x + (1 - c||x||^2) y)
              / (1 + 2c<x,y> + c^2||x||^2||y||^2)
    residual = x (-) q = x (+) (-q),  cumulative = cumulative (+) q
    decoder input = log_0(cumulative) = atanh(sqrt(c)||z||) z / (sqrt(c)||z||)

The per-level commitment/codebook targets are the tangent-space images of the
residual and the picked codeword (the base MSE formulas apply to those tangents;
this is the only architectural adaptation and is recorded in the source
manifest).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from model.layers import RQLayer, VQLayer
from losses.codebook import codebook_loss
from losses.commitment import commitment_loss

CURVATURE = 1.0
EPS = 1e-8


def _ball(x: torch.Tensor, c: float = CURVATURE) -> torch.Tensor:
    norm = x.norm(dim=-1, keepdim=True)
    scale = torch.where(norm > EPS,
                        (torch.tanh(math.sqrt(c) * norm).clamp(max=1.0 - 1e-6)) / (math.sqrt(c) * norm),
                        torch.ones_like(norm))
    return x * scale


def _log0(b: torch.Tensor, c: float = CURVATURE) -> torch.Tensor:
    norm = b.norm(dim=-1, keepdim=True).clamp(max=1.0 - 1e-6)
    scale = torch.where(norm > EPS,
                        torch.atanh(math.sqrt(c) * norm) / (math.sqrt(c) * norm),
                        torch.ones_like(norm))
    return b * scale


def _mobius_add(x: torch.Tensor, y: torch.Tensor, c: float = CURVATURE) -> torch.Tensor:
    x2 = x.pow(2).sum(-1, keepdim=True)
    y2 = y.pow(2).sum(-1, keepdim=True)
    xy = (x * y).sum(-1, keepdim=True)
    num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
    den = (1 + 2 * c * xy + c * c * x2 * y2).clamp_min(EPS)
    return num / den


def _mobius_sub(x: torch.Tensor, y: torch.Tensor, c: float = CURVATURE) -> torch.Tensor:
    return _mobius_add(x, -y, c)


class HyperbolicVQLayer(VQLayer):
    """The ball codebook: entries live in the ball; selection uses the ball metric."""

    def __init__(self, codebook_size, codebook_dim, beta=0.25, sk_epsilon=-1.0,
                 sk_iters=-1, distance=None):
        super().__init__(codebook_size, codebook_dim, beta, sk_epsilon, sk_iters,
                         distance=distance)

    def _distances(self, latent: torch.Tensor) -> torch.Tensor:
        c = CURVATURE
        b_lat = _ball(latent)
        b_emb = _ball(self.get_code_embs()).t()
        diff2 = (b_lat.pow(2).sum(1, keepdim=True) - 2 * b_lat @ b_emb
                 + b_emb.pow(2).sum(0, keepdim=True))
        denom = ((1 - c * b_lat.pow(2).sum(1, keepdim=True).clamp(max=1 - 1e-6))
                 * (1 - c * b_emb.pow(2).sum(0, keepdim=True).clamp(max=1 - 1e-6))).clamp_min(1e-8)
        arg = (1 + 2 * c * diff2 / denom).clamp_min(1.0 + 1e-7)
        return (2.0 / c) * torch.acosh(arg)

    def forward(self, x: torch.Tensor, infer_use_sk: bool = False):
        latent = x.view(-1, self.dim)
        embed_ind = self._indices(self._distances(latent), infer_use_sk)
        used = F.one_hot(embed_ind, self.n_embed).sum(0)
        from torch import distributed
        if distributed.is_initialized() and infer_use_sk is False and not getattr(self, "_skip_ddp_reduce", False):
            distributed.all_reduce(used, op=distributed.ReduceOp.SUM)
        unused_codes = int((used == 0).sum().item())
        picked_ball = _ball(self.get_code_embs())[embed_ind]
        picked = _log0(picked_ball)
        quant_parts = (commitment_loss(latent, picked), codebook_loss(latent, picked))
        x_q = x + (picked - x).detach()
        return x_q, quant_parts, unused_codes, embed_ind.view(*x.shape[:-1])

    def embed_code(self, embed_id: torch.Tensor) -> torch.Tensor:
        return F.embedding(embed_id, _log0(_ball(self.get_code_embs())))


class HyperbolicRQLayer(RQLayer):
    """Ball-space residual stack: Moebius codeword combination and residual updates."""

    def __init__(self, config, distance=None):
        super().__init__(config, distance=distance)
        self.vq_layers = torch.nn.ModuleList([
            HyperbolicVQLayer(layer.n_embed, layer.dim, layer.beta,
                              layer.sk_epsilon if layer.use_sk else -1.0,
                              layer.sk_iters if layer.use_sk else -1,
                              distance=self.distance)
            for layer in self.vq_layers
        ])

    def forward(self, x: torch.Tensor, infer_use_sk: bool = False):
        latent = x.view(x.shape[0], self.codebook_dim)
        ball_z = _ball(latent)
        cumulative = torch.zeros_like(ball_z)
        residual = ball_z
        quantized = torch.zeros_like(latent)
        parts = []
        idxs = []
        unused = 0
        for layer in self.vq_layers:
            tangent = _log0(residual)
            q_ball = _ball(layer.get_code_embs())
            embed_ind = layer._indices(layer._distances(tangent), infer_use_sk)
            picked_ball = q_ball[embed_ind]
            picked = _log0(picked_ball)
            parts.append((commitment_loss(tangent, picked), codebook_loss(tangent, picked)))
            used = F.one_hot(embed_ind, layer.n_embed).sum(0)
            unused += int((used == 0).sum().item())
            idxs.append(embed_ind)
            residual = _mobius_sub(residual, picked_ball)          # ball residual (Möbius)
            cumulative = _mobius_add(cumulative, picked_ball)      # ball cumulative
            quantized = _log0(cumulative)
        self.last_stats = {
            "residual_norm": float(residual.norm(dim=-1).mean().detach()),
            "ball_radius": float(cumulative.norm(dim=-1).mean().detach()),
        }
        return quantized.view(x.shape), parts, unused, torch.stack(idxs, 1)

    def init_codebook(self, x: torch.Tensor, device) -> torch.Tensor:
        """Initialise per level on the same ball recursion as the forward (issue 484).

        The residual is maintained in ball coordinates; each level fits the KMeans on
        log_0 of the current ball residual, picks with the same Poincare distance, and
        hands the next level the Moebius residual, so initialisation and training are
        one geometry.
        """
        from sklearn.cluster import KMeans
        residual_ball = _ball(x.view(x.shape[0], self.codebook_dim))
        for layer in self.vq_layers:
            tangent = _log0(residual_ball)
            kmeans = KMeans(n_clusters=layer.n_embed, n_init="auto").fit(
                tangent.detach().cpu().numpy())
            centers = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32, device=device)
            layer.embed.weight.data.copy_(centers)
            idx = layer._distances(tangent).argmin(-1)
            picked_ball = _ball(layer.get_code_embs())[idx]
            residual_ball = _mobius_sub(residual_ball, picked_ball)
        return _log0(residual_ball)
