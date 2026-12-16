"""RQ-VAE layers migrated from RecBole3.0.

The implementation intentionally keeps RecBole3.0's contracts: optional
Sinkhorn assignment on the last level and the same straight-through
quantization losses.  This candidate changes only the code-selection distance:
the residual is compared with each codebook on the four-block product manifold
calibrated by issue729.  With all four curvatures zero, the distance is the
original squared Euclidean distance.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as distributed
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans


# Issue #729 calibrated product manifold.  These are frozen source constants;
# they are not training variables and must not be overridden by CLI/env.
BLOCKS = 4
BLOCK_DIM = 8
MIXED_CURVATURES = (-0.9941808581352234, -0.9942655563354492, 0.4874923825263977, 0.19305314123630524)
MIXED_BLOCK_SCALES = (0.8212733864784241, 0.6864602565765381, 0.9929460287094116, 0.9913827776908875)
_CURV_EPS = 1e-5
_CURV_BETA = 0.70
_ATANH_MAX = 1.0 - 1e-5


def _abs_curvature(c: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(c.abs().clamp_min(1e-24))


def _exp_map(v: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Origin exponential map; all branches remain attached to autograd."""
    r = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    safe = r.clamp_min(1e-12)
    s = _abs_curvature(c)
    r_eff = r / (1.0 + (s * r / _CURV_BETA) ** 4) ** 0.25
    pos = torch.tan(s * r_eff) / (s * safe) * v
    neg = torch.tanh(s * r) / (s * safe) * v
    zero = (1.0 + c * r * r / 3.0) * v
    return torch.where(c > _CURV_EPS, pos, torch.where(c < -_CURV_EPS, neg, zero))


def _mobius_add(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    x2 = (x * x).sum(-1, keepdim=True)
    y2 = (y * y).sum(-1, keepdim=True)
    xy = (x * y).sum(-1, keepdim=True)
    numerator = (1.0 - 2.0 * c * xy - c * y2) * x + (1.0 + c * x2) * y
    denominator = (1.0 - 2.0 * c * xy + c * c * x2 * y2).clamp_min(1e-4)
    return numerator / denominator


def _log_norm(w: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    nw = torch.linalg.vector_norm(w, dim=-1)
    s = _abs_curvature(c)
    pos = torch.atan(s * nw) / s
    neg = torch.atanh(torch.clamp(s * nw, max=_ATANH_MAX)) / s
    zero = nw * (1.0 - c * nw * nw / 3.0)
    return torch.where(c > _CURV_EPS, pos, torch.where(c < -_CURV_EPS, neg, zero))


def _block_distance(
    yu: torch.Tensor,
    yv: torch.Tensor,
    c: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Issue729 block geodesic: complete exp -> Mobius -> log."""
    pu = _exp_map(yu / scale, c)
    pv = _exp_map(yv / scale, c)
    w = _mobius_add(-pu, pv, c)
    return _log_norm(w, c)


def _euclidean_squared(latent: torch.Tensor, code_embs: torch.Tensor) -> torch.Tensor:
    return (
        latent.pow(2).sum(1, keepdim=True)
        - 2 * latent @ code_embs.t()
        + code_embs.pow(2).sum(1, keepdim=True).t()
    )


def mixed_curvature_distances(
    latent: torch.Tensor,
    code_embs: torch.Tensor,
    curvatures: tuple[float, ...] = MIXED_CURVATURES,
    block_scales: tuple[float, ...] = MIXED_BLOCK_SCALES,
) -> torch.Tensor:
    """Squared product-manifold distance from each latent to each code.

    The four 8-d blocks use the calibrated hyperbolic/spherical geodesic.
    If all curvatures are zero, the block scales are bypassed and the result is
    exactly the original squared Euclidean distance (bitwise identical formula).
    """
    if latent.ndim != 2 or code_embs.ndim != 2:
        raise ValueError("latent and code_embs must be 2-d")
    if latent.shape[1] != BLOCKS * BLOCK_DIM or code_embs.shape[1] != BLOCKS * BLOCK_DIM:
        raise ValueError("mixed curvature selection requires 32-d latents and codes")
    c = torch.as_tensor(curvatures, dtype=latent.dtype, device=latent.device)
    scales = torch.as_tensor(block_scales, dtype=latent.dtype, device=latent.device)
    if c.shape != (BLOCKS,) or scales.shape != (BLOCKS,):
        raise ValueError("four curvatures and four block scales are required")
    if not bool(torch.isfinite(c).all()) or not bool(torch.isfinite(scales).all()):
        raise ValueError("curvatures and block scales must be finite")
    if bool(torch.all(c == 0)):
        # The zero-curvature limit must reproduce Phase 1 exactly.  Bypass the
        # calibrated scales (they would otherwise make this a scaled Euclidean
        # distance and could change the argmin).
        return _euclidean_squared(latent, code_embs)

    parts: list[torch.Tensor] = []
    for k in range(BLOCKS):
        sl = slice(k * BLOCK_DIM, (k + 1) * BLOCK_DIM)
        d = _block_distance(
            latent[:, None, sl],
            code_embs[None, :, sl],
            c[k],
            scales[k],
        )
        parts.append(d.square())
    return torch.stack(parts, dim=0).sum(dim=0)


class MLP(nn.Module):
    """RecBole3.0's dropout/linear/ReLU MLP helper."""

    def __init__(self, hidden_sizes: list[int], dropout: float = 0.0):
        super().__init__()
        modules: list[nn.Module] = []
        for input_size, output_size in zip(hidden_sizes[:-1], hidden_sizes[1:]):
            modules.extend((nn.Dropout(p=dropout), nn.Linear(input_size, output_size), nn.ReLU()))
        if modules:
            modules.pop()  # no activation after the output projection
        self.mlp = nn.Sequential(*modules)

    def init_tiger_weights(self) -> None:
        """Use the Xavier initialization used by the upstream TIGER RQ-VAE."""
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)



class VQLayer(nn.Module):
    """Trainable vector quantizer from RecBole3.0."""

    def __init__(
        self,
        codebook_size: int,
        codebook_dim: int,
        beta: float = 0.25,
        sk_epsilon: float = -1.0,
        sk_iters: int = -1,
    ):
        super().__init__()
        self.dim = int(codebook_dim)
        self.n_embed = int(codebook_size)
        self.beta = float(beta)
        self.use_sk = sk_epsilon > 0 and sk_iters > 0
        self.sk_epsilon = float(sk_epsilon)
        self.sk_iters = int(sk_iters)
        self.embed = nn.Embedding(self.n_embed, self.dim)
        # Set by RQLayer: only the final (L3) layer uses mixed selection.
        self.level = 0
        self.use_mixed_selection = False

    def get_code_embs(self) -> nn.Parameter:
        return self.embed.weight

    def _copy_init_embed(self, init_embed: torch.Tensor) -> None:
        self.embed.weight.data.copy_(init_embed)

    @staticmethod
    def center_distance(distances: torch.Tensor) -> torch.Tensor:
        max_distance = distances.max()
        min_distance = distances.min()
        middle = (max_distance + min_distance) / 2
        amplitude = max_distance - middle + 1e-5
        if not bool(amplitude > 0):
            raise ValueError("Cannot center a constant distance matrix.")
        return (distances - middle) / amplitude

    @torch.no_grad()
    def sinkhorn(
        self,
        distances: torch.Tensor,
        epsilon: float = 0.003,
        iterations: int = 5,
    ) -> torch.Tensor:
        q = torch.exp(-distances / epsilon)
        batch_size, codebook_size = q.shape
        q /= q.sum(-1, keepdim=True).sum(-2, keepdim=True)
        for _ in range(iterations):
            q /= q.sum(0, keepdim=True)
            q /= codebook_size
            q /= q.sum(1, keepdim=True)
            q /= batch_size
        q *= batch_size
        return q

    def _euclidean_distances(self, latent: torch.Tensor) -> torch.Tensor:
        return _euclidean_squared(latent, self.get_code_embs())

    def _distances(self, latent: torch.Tensor) -> torch.Tensor:
        # L3-only: RQLayer enables this on the final layer.  L1/L2 and small
        # diagnostic widths stay on the inherited Euclidean path.
        if not self.use_mixed_selection or self.dim != BLOCKS * BLOCK_DIM:
            return self._euclidean_distances(latent)
        return mixed_curvature_distances(
            latent, self.get_code_embs(), MIXED_CURVATURES, MIXED_BLOCK_SCALES
        )

    def _indices(self, distances: torch.Tensor, infer_use_sk: bool) -> torch.Tensor:
        if (self.training and self.use_sk) or (self.use_sk and infer_use_sk):
            centered = self.center_distance(distances).double()
            q = self.sinkhorn(centered, self.sk_epsilon, self.sk_iters)
            if torch.isnan(q).any() or torch.isinf(q).any():
                raise RuntimeError("Sinkhorn assignment returned NaN or infinity.")
            return torch.argmax(q, dim=-1)
        return torch.argmin(distances, dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        infer_use_sk: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
        latent = x.view(-1, self.dim)
        cost = self._distances(latent)
        embed_ind = self._indices(cost, infer_use_sk)
        onehot = F.one_hot(embed_ind, self.n_embed)
        used = onehot.sum(0)
        # Skip the DDP all_reduce when running inference on rank 0 only:
        # the unused-code accounting is a per-rank stat, and a single-rank
        # all_reduce would deadlock waiting for the other 3 ranks to join.
        if distributed.is_initialized() and infer_use_sk is False and not getattr(self, "_skip_ddp_reduce", False):
            distributed.all_reduce(used, op=distributed.ReduceOp.SUM)
        unused_codes = int((used == 0).sum().item())

        x_q = F.embedding(embed_ind, self.get_code_embs()).view(x.shape)
        quant_loss = F.mse_loss(x_q, x.detach()) + self.beta * F.mse_loss(x, x_q.detach())
        x_q = x + (x_q - x).detach()
        return x_q, quant_loss, unused_codes, embed_ind.view(*x.shape[:-1])

    def embed_code(self, embed_id: torch.Tensor) -> torch.Tensor:
        return F.embedding(embed_id, self.get_code_embs())

    def init_codebook(self, x: torch.Tensor, device: torch.device) -> torch.Tensor:
        kmeans = KMeans(n_clusters=self.n_embed, n_init="auto", random_state=42).fit(x.detach().cpu().numpy())
        centers = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32, device=device)
        if distributed.is_initialized():
            distributed.broadcast(centers, 0)
        self._copy_init_embed(centers.clone())
        # Keep the KMeans/residual initialisation Euclidean; only forward
        # selection uses the calibrated product-manifold distance.
        embed_ind = torch.argmin(self._euclidean_distances(x), dim=-1).view(*x.shape[:-1])
        return x - self.embed_code(embed_ind)


class EMAVQLayer(VQLayer):
    """EMA variant from RecBole3.0."""

    def __init__(
        self,
        codebook_size: int,
        codebook_dim: int,
        beta: float = 0.25,
        sk_epsilon: float = -1.0,
        sk_iters: int = -1,
        decay: float = 0.99,
        eps: float = 1e-5,
    ):
        super().__init__(codebook_size, codebook_dim, beta, sk_epsilon, sk_iters)
        self.decay = float(decay)
        self.eps = float(eps)
        embed = torch.zeros(self.n_embed, self.dim)
        self.embed = nn.Parameter(embed, requires_grad=False)
        nn.init.xavier_normal_(self.embed)
        self.register_buffer("embed_avg", embed.clone())
        self.register_buffer("cluster_size", torch.ones(self.n_embed))

    def _copy_init_embed(self, init_embed: torch.Tensor) -> None:
        self.embed.data.copy_(init_embed)
        self.embed_avg.data.copy_(init_embed)
        self.cluster_size.data.copy_(torch.ones(self.n_embed, device=init_embed.device))

    def get_code_embs(self) -> nn.Parameter:
        return self.embed

    def forward(
        self,
        x: torch.Tensor,
        infer_use_sk: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
        latent = x.view(-1, self.dim)
        embed_ind = self._indices(self._distances(latent), infer_use_sk)
        x_q = F.embedding(embed_ind, self.get_code_embs()).view(x.shape)

        if self.training:
            onehot = F.one_hot(embed_ind, self.n_embed).type(latent.dtype)
            used = onehot.sum(0)
            embed_sum = onehot.t() @ latent
            if distributed.is_initialized():
                distributed.all_reduce(used, op=distributed.ReduceOp.SUM)
                distributed.all_reduce(embed_sum, op=distributed.ReduceOp.SUM)
            unused_codes = int((used == 0).sum().item())
            self.cluster_size.data.mul_(self.decay).add_(used, alpha=1 - self.decay)
            self.embed_avg.data.mul_(self.decay).add_(embed_sum, alpha=1 - self.decay)
            n = self.cluster_size.sum()
            norm_w = n * (self.cluster_size + self.eps) / (n + self.n_embed * self.eps)
            self.embed.data.copy_(self.embed_avg / norm_w.unsqueeze(1))
        else:
            used = F.one_hot(embed_ind, self.n_embed).sum(0)
            if distributed.is_initialized():
                distributed.all_reduce(used, op=distributed.ReduceOp.SUM)
            unused_codes = int((used == 0).sum().item())

        quant_loss = self.beta * F.mse_loss(x, x_q.detach())
        x_q = x + (x_q - x).detach()
        return x_q, quant_loss, unused_codes, embed_ind.view(*x.shape[:-1])


class SimVQLayer(VQLayer):
    """SimVQ variant retained for source-level compatibility."""

    def __init__(
        self,
        codebook_size: int,
        codebook_dim: int,
        beta: float = 0.25,
        sk_epsilon: float = -1.0,
        sk_iters: int = -1,
        fix_code_embs: bool = False,
    ):
        super().__init__(codebook_size, codebook_dim, beta, sk_epsilon, sk_iters)
        nn.init.xavier_normal_(self.embed.weight)
        self.embed_proj = nn.Linear(self.dim, self.dim, bias=False)
        if fix_code_embs:
            for parameter in self.embed.parameters():
                parameter.requires_grad = False

    def get_code_embs(self) -> Any:
        return self.embed_proj(self.embed.weight)

    def _copy_init_embed(self, init_embed: torch.Tensor) -> None:
        del init_embed  # SimVQ initializes through its projection.


class RQLayer(nn.Module):
    """Residual stack matching RecBole3.0's RQLayer."""

    def __init__(self, config: Any):
        super().__init__()
        self.config = config
        self.codebook_num = int(config.codebook_num)
        self.codebook_dim = int(config.codebook_dim)
        if isinstance(config.codebook_size, int):
            sizes = [int(config.codebook_size)] * self.codebook_num
        else:
            sizes = [int(size) for size in config.codebook_size]
            if len(sizes) != self.codebook_num:
                raise ValueError("codebook_size must have one entry per quantization level")
        self.codebook_sizes = sizes
        self.vq_type = str(config.vq_type)
        self.vq_beta = float(config.beta)
        self.sk_epsilon = float(config.sk_epsilon)
        self.sk_iters = int(config.sk_iters)

        layers: list[nn.Module] = []
        for level, size in enumerate(self.codebook_sizes):
            epsilon = self.sk_epsilon if level == self.codebook_num - 1 else -1.0
            iterations = self.sk_iters if level == self.codebook_num - 1 else -1
            if self.vq_type == "vq":
                layer = VQLayer(size, self.codebook_dim, self.vq_beta, epsilon, iterations)
            elif self.vq_type == "ema":
                layer = EMAVQLayer(size, self.codebook_dim, self.vq_beta, epsilon, iterations, config.ema_decay)
            elif self.vq_type == "simvq":
                layer = SimVQLayer(size, self.codebook_dim, self.vq_beta, epsilon, iterations, config.fix_code_embs)
            else:
                raise ValueError(f"Unsupported vq_type: {self.vq_type}")
            layer.level = level + 1
            layer.use_mixed_selection = bool(level == self.codebook_num - 1)
            layers.append(layer)
        self.vq_layers = nn.ModuleList(layers)

    def forward(
        self,
        x: torch.Tensor,
        infer_use_sk: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]:
        quantized_x = torch.zeros(x.shape[0], self.codebook_dim, device=x.device)
        sum_quant_loss: torch.Tensor | float = 0.0
        num_unused_codes = 0.0
        output = torch.empty(x.shape[0], self.codebook_num, dtype=torch.long, device=x.device)
        residual = x
        for level, vq_layer in enumerate(self.vq_layers):
            quant, quant_loss, unused, indices = vq_layer(residual, infer_use_sk)
            residual = residual - quant
            quantized_x = quantized_x + quant
            sum_quant_loss = sum_quant_loss + quant_loss
            num_unused_codes += unused
            output[:, level] = indices
        return quantized_x, sum_quant_loss / self.codebook_num, num_unused_codes, output

    def init_codebook(self, x: torch.Tensor, device: torch.device) -> torch.Tensor:
        residual = x
        for vq_layer in self.vq_layers:
            residual = vq_layer.init_codebook(residual, device)
        return residual
