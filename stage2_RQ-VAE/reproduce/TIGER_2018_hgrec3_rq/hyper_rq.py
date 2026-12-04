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


def _ball(x: torch.Tensor, c: float = CURVATURE,
          radial_scale: float = 1.0) -> torch.Tensor:
    """exp_0 with a fixed radial scale (issue 535).

    The scale stretches the tangent radial input before the tanh, so a fixed
    positive multiplier can keep the ball image inside the resolvable band when
    the encoder's latent norms are much smaller than one.  ``radial_scale=1``
    reproduces the plain exp_0.
    """
    # Issue 588: the scaled exp_0 has Jacobian s*I at the origin.  With
    # u = sqrt(c)*s*||x|| the radial multiplier is s*tanh(u)/u, whose u -> 0
    # limit is s; the division denominator is always valid.
    norm = x.norm(dim=-1, keepdim=True)
    u = math.sqrt(c) * radial_scale * norm
    safe_u = torch.where(u > EPS, u, torch.ones_like(u))
    factor = torch.where(u > EPS,
                         radial_scale * torch.tanh(u).clamp(max=1.0 - 1e-6) / safe_u,
                         torch.full_like(norm, radial_scale))
    return x * factor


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


def _squared_poincare(p: torch.Tensor, q: torch.Tensor, c: float = CURVATURE) -> torch.Tensor:
    """The squared Poincare distance between two ball points (issue 491).

    The asinh form has bounded gradients (issue #179's finding): the acosh form's
    derivative diverges for near-coincident pairs, which is exactly the post-
    selection case and collapsed the codebooks in the smoke.
    """
    p2 = p.pow(2).sum(-1, keepdim=True).clamp(max=1 - 1e-6)
    q2 = q.pow(2).sum(-1, keepdim=True).clamp(max=1 - 1e-6)
    diff = ((p - q).pow(2).sum(-1, keepdim=True)).clamp_min(0.0).sqrt()
    denom = ((1 - c * p2) * (1 - c * q2)).clamp_min(1e-8).sqrt()
    root = (c ** 0.5) * diff / denom
    d = (2.0 / (c ** 0.5)) * torch.asinh(root)
    return d * d


def _poincare_dist(latent: torch.Tensor, codes: torch.Tensor,
                   latent_scale: float = 1.0, code_scale: float = 1.0,
                   c: float = CURVATURE, chunk: int = 256) -> torch.Tensor:
    """Poincare distance by direct coordinate differences (issue 547).

    The previous scorer built ``1 + 2c*diff2/denom`` and clamped it at 1+1e-7,
    so nearby pairs collapsed to the same score.  The equivalent
    ``2/sqrt(c) * asinh(sqrt(c*diff2/denom))`` form keeps the small distances
    distinct; the ball-boundary guards stay.  The codebook is consumed in blocks
    so the (N, m, d) differences stay bounded.
    """
    b_lat = _ball(latent, radial_scale=latent_scale)
    b_codes = _ball(codes, radial_scale=code_scale)
    # Issue 548: A = 1 - c||p||^2 and B = 1 - c||q||^2 enter the asinh argument
    # as the protected product A*B, with no extra square roots; the earlier form
    # multiplied sqrt(A)*sqrt(B) and opened the ratio again.
    latA = (1.0 - c * (b_lat * b_lat).sum(-1, keepdim=True).clamp(max=1.0 - 1e-6)).clamp_min(1e-8)
    blocks = []
    for start in range(0, b_codes.shape[0], chunk):
        blk = b_codes[start:start + chunk]
        diff2 = (b_lat[:, None, :] - blk[None, :, :]).pow(2).sum(-1)
        blkB = (1.0 - c * (blk * blk).sum(-1, keepdim=True).clamp(max=1.0 - 1e-6)).clamp_min(1e-8)
        denom = (latA * blkB.t()).clamp_min(1e-8)
        blocks.append((2.0 / c ** 0.5) * torch.asinh((c * diff2 / denom).clamp_min(0.0).sqrt()))
    return torch.cat(blocks, dim=1)


class HyperbolicVQLayer(VQLayer):
    """The ball codebook: entries live in the ball; selection uses the ball metric."""

    def __init__(self, codebook_size, codebook_dim, beta=0.25, sk_epsilon=-1.0,
                 sk_iters=-1, distance=None):
        super().__init__(codebook_size, codebook_dim, beta, sk_epsilon, sk_iters,
                         distance=distance)
        self.radial_scale = 1.0

    def _distances(self, latent: torch.Tensor) -> torch.Tensor:
        return _poincare_dist(latent, self.get_code_embs(), self.radial_scale, self.radial_scale)

    def forward(self, x: torch.Tensor, infer_use_sk: bool = False):
        latent = x.view(-1, self.dim)
        embed_ind = self._indices(self._distances(latent), infer_use_sk)
        used = F.one_hot(embed_ind, self.n_embed).sum(0)
        from torch import distributed
        if distributed.is_initialized() and infer_use_sk is False and not getattr(self, "_skip_ddp_reduce", False):
            distributed.all_reduce(used, op=distributed.ReduceOp.SUM)
        unused_codes = int((used == 0).sum().item())
        picked_ball = _ball(self.get_code_embs(), radial_scale=self.radial_scale)[embed_ind]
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
        # Issue 535/540: the fixed positive radial scale calibrated once from the
        # training latent norms; every ball call below reuses it. It is a buffer
        # so a reloaded checkpoint exports with the same scale.
        self.register_buffer("radial_scale_t", torch.tensor(1.0))
        # Issue 583: the second level's selection uses its own fixed scale,
        # calibrated from the level-2 residual norms at initialisation.
        self.register_buffer("level2_scale_t", torch.tensor(1.0))
        for layer in self.vq_layers:
            layer.radial_scale = 1.0

    @property
    def radial_scale(self) -> float:
        return float(self.radial_scale_t.item())

    @property
    def level2_scale(self) -> float:
        return float(self.level2_scale_t.item())

    def _set_level2_scale(self, scale: float) -> None:
        self.level2_scale_t.fill_(float(min(100.0, max(1e-3, scale))))

    def _set_radial_scale(self, scale: float) -> None:
        scale = float(min(100.0, max(1e-3, scale)))
        self.radial_scale_t.fill_(scale)
        for layer in self.vq_layers:
            layer.radial_scale = scale

    def forward(self, x: torch.Tensor, infer_use_sk: bool = False):
        """The author's tangent recurrence (zar123123/HG-Rec, issue 486).

        Each level maps the current tangent residual and the codebook into the ball
        with expmap0 to score the selection, takes the selected code word's tangent
        vector, accumulates the code words in the tangent space and derives the next
        tangent residual from that accumulation.
        """
        latent = x.view(x.shape[0], self.codebook_dim)
        residual = latent
        cumulative = torch.zeros_like(latent)
        parts = []
        idxs = []
        unused = 0
        n_layers = len(self.vq_layers)
        for level, layer in enumerate(self.vq_layers):
            # Issue 588: the #549 global scale is used everywhere.
            ball_res = _ball(residual, radial_scale=self.radial_scale)
            cost = _poincare_dist(residual, layer.get_code_embs(),
                                  self.radial_scale, self.radial_scale)
            # Issue 575: training and the terminal SID export share the per-level
            # argmin on the same Poincare cost, matching the author's greedy path
            # and the initialisation; the shared Sinkhorn implementation is kept
            # for the other arms.
            embed_ind = layer._indices(cost, infer_use_sk)
            picked = layer.get_code_embs()[embed_ind]              # tangent code word
            ball_picked = _ball(picked, radial_scale=self.radial_scale)
            # Issue 592: when the ball radius truncates, the picked contribution
            # uses the pullback log0(p)/s of the same projected ball point so the
            # accumulation and the next residual match the scored codeword; an
            # untruncated codeword keeps its original parameter vector.
            _u_sel = math.sqrt(CURVATURE) * self.radial_scale * picked.norm(dim=-1, keepdim=True)
            # Issue 594: the pullback triggers exactly when the ball projection's
            # tanh clamp truncates the radius, sharing the same predicate.
            _trunc_sel = torch.tanh(_u_sel) > 1.0 - 1e-6
            _pull_sel = _log0(ball_picked) / self.radial_scale
            picked_eff = torch.where(_trunc_sel, _pull_sel, picked)
            # The common quantisation terms keep the baseline structure (two terms,
            # beta weight, aggregation) but measure the squared Poincare distance
            # between the ball images of the residual and the selected code word,
            # with expmap0/projection/curvature identical to the selection (issue
            # 491); the commitment term only feeds the residual side and the codebook
            # term only the code-word side. The accumulation uses the straight-through
            # value (issue 487).
            # Issue 549 comparison outcome: the both-unit mapping keeps the terms
            # at the centre (small distances, weak gradients) and the smoke
            # collapses; the admitted #535 form keeps the residual at the unit
            # scale and the picked code word at the calibrated scale, which is the
            # only variant whose smoke passed. The short comparison (occupancy at
            # init / first update / first export) attributes the difference to the
            # term scale, not to the selection distance.
            # Issue 557: the #549 loss geometry (unit residual, calibrated code
            # word); the only change on top of #549 is the straight-through gain.
            # Issue 559: the commitment term's code-word side uses the unit ball
            # image (the encoder's own geometry); the codebook term keeps the
            # calibrated image.
            ball_res_u = _ball(residual)
            ball_picked_c = _ball(picked, radial_scale=self.radial_scale)
            # Issue 566: back to the #549 loss geometry (unit residual, calibrated
            # code word); the only change is the decoder input below.
            commit_term = _squared_poincare(ball_res_u, ball_picked_c.detach()).mean()
            book_term = _squared_poincare(ball_res_u.detach(), ball_picked_c).mean()
            parts.append((commit_term, book_term))
            used = F.one_hot(embed_ind, layer.n_embed).sum(0)
            unused += int((used == 0).sum().item())
            idxs.append(embed_ind)
            # Straight-through: the value is the picked code word; the gradient
            # flows to the residual with the 1/n_layers gain so the accumulated
            # decoder path keeps a unit reconstruction-to-encoder gain (issue 544).
            # Issue 546: the code word itself is detached here, so the
            # reconstruction gradient reaches the encoder only through the
            # residual path and never leaks into the codebook entry.
            # Issue 561: back to the #549 straight-through gain (1/n).
            picked_st = picked_eff.detach() + (residual - residual.detach()) / n_layers
            cumulative = cumulative + picked_st                     # tangent accumulation
            # Issue 596: the next level's residual is the hyperbolic displacement
            # r = log0((-exp0(s*sg(a))) (+) exp0(s*z))/s with the prefix stopped by
            # gradient; the first-level input z keeps its gradient.
            _a = cumulative.detach()
            _bz = _ball(latent, radial_scale=self.radial_scale)
            _neg_ba = -_ball(_a, radial_scale=self.radial_scale)
            residual = _log0(_mobius_add(_neg_ba, _bz)) / self.radial_scale
        self.last_stats = {
            "residual_norm": float(residual.norm(dim=-1).mean().detach()),
            "ball_radius": float(_ball(cumulative, radial_scale=self.radial_scale).norm(dim=-1).mean().detach()),
        }
        # Issue 571: restore the #549 tangent-space cumulative as the decoder
        # input; the reconstruction gradient flows along that path.
        self.last_stats["decoder_input_norm"] = float(cumulative.norm(dim=-1).mean().detach())
        return cumulative.view(x.shape), parts, unused, torch.stack(idxs, 1)

    def init_codebook(self, x: torch.Tensor, device) -> torch.Tensor:
        """Initialise per level with the author's tangent recursion (issue 486).

        The KMeans fits the current tangent residual; the selection scores through
        expmap0 in the ball; the selected code word accumulates in the tangent space
        and the next residual is the tangent difference.
        """
        from sklearn.cluster import KMeans
        latent = x.view(x.shape[0], self.codebook_dim)
        # Issue 535: the fixed positive scale puts the median radial at one, the
        # middle of the resolvable band, instead of the near-zero ball images the
        # degenerate matrix of issue 491 produced.
        norms = latent.norm(dim=-1)
        median_norm = float(norms.median().item()) if norms.numel() else 1.0
        # The median radial maps to 0.5, the middle of tanh's resolvable band;
        # a target of 1.0 pushed the median point to the boundary and collapsed
        # the codebooks (issue 535's first attempt).
        self._set_radial_scale(0.1 / max(median_norm, 1e-3))
        residual = latent
        cumulative = torch.zeros_like(latent)
        self.last_init_stats = []
        for level, layer in enumerate(self.vq_layers):
            kmeans = KMeans(n_clusters=layer.n_embed, n_init="auto", random_state=42).fit(
                residual.detach().cpu().numpy())
            centers = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32, device=device)
            layer.embed.weight.data.copy_(centers)
            # Issue 573: the extra #568 Lloyd iterations are disabled; the
            # seeded Euclidean KMeans start is kept as in #549.
            # Issue 588: the #549 global scale is used everywhere.
            cost = _poincare_dist(residual, layer.get_code_embs(),
                                  self.radial_scale, self.radial_scale)
            idx = cost.argmin(-1)
            counts = torch.bincount(idx, minlength=layer.n_embed)
            self.last_init_stats.append({
                "level_unique": int((counts > 0).sum()),
                "max_cluster_share": float(counts.max()) / float(len(idx)),
            })
            picked = layer.get_code_embs()[idx]
            # Issue 592: same pullback rule during initialisation.
            _bp = _ball(picked, radial_scale=self.radial_scale)
            _u = math.sqrt(CURVATURE) * self.radial_scale * picked.norm(dim=-1, keepdim=True)
            _trunc = torch.tanh(_u) > 1.0 - 1e-6
            picked = torch.where(_trunc, _log0(_bp) / self.radial_scale, picked)
            cumulative = cumulative + picked
            # Issue 596: hyperbolic displacement residual for the next level.
            _bz = _ball(latent, radial_scale=self.radial_scale)
            _neg_ba = -_ball(cumulative.detach(), radial_scale=self.radial_scale)
            residual = _log0(_mobius_add(_neg_ba, _bz)) / self.radial_scale
        return residual
