"""RQ-VAE layers migrated from RecBole3.0.

The implementation intentionally keeps RecBole3.0's contracts: Euclidean
residual quantization, optional Sinkhorn assignment on the last level, and
the same straight-through quantization losses.  The HG-Rec runner consumes
the generated integer SIDs; it does not alter the T5 recommender.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as distributed
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans

# The losses are their own modules; a quantiser reports the two errors it measured
# and never builds the scalar itself.
from losses.codebook import codebook_loss
from losses.commitment import commitment_loss

# The metric is its own module; the quantiser only calls what it was handed.
from distances import build_distance
from .qinco import QincoLayer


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
        distance=None,
    ):
        super().__init__()
        self.dim = int(codebook_dim)
        self.n_embed = int(codebook_size)
        self.beta = float(beta)
        self.use_sk = sk_epsilon > 0 and sk_iters > 0
        self.sk_epsilon = float(sk_epsilon)
        self.sk_iters = int(sk_iters)
        # The metric is injected; a quantiser without one falls back to the registry's
        # default so existing callers (a probe, a framework check) keep working.
        self.distance = distance if distance is not None else build_distance()
        self.embed = nn.Embedding(self.n_embed, self.dim)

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

    def _distances(self, latent: torch.Tensor) -> torch.Tensor:
        """The metric is the object handed in; this layer owns no formula."""
        return self.distance(latent, self.get_code_embs())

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
        embed_ind = self._indices(self._distances(latent), infer_use_sk)
        onehot = F.one_hot(embed_ind, self.n_embed)
        used = onehot.sum(0)
        # Skip the DDP all_reduce when running inference on rank 0 only:
        # the unused-code accounting is a per-rank stat, and a single-rank
        # all_reduce would deadlock waiting for the other 3 ranks to join.
        if distributed.is_initialized() and infer_use_sk is False and not getattr(self, "_skip_ddp_reduce", False):
            distributed.all_reduce(used, op=distributed.ReduceOp.SUM)
        unused_codes = int((used == 0).sum().item())

        x_q = F.embedding(embed_ind, self.get_code_embs()).view(x.shape)
        # The formula lives in losses/quantization.py; this layer only reports the
        # two mean squared errors the term is made of.
        quant_parts = (commitment_loss(latent, x_q), codebook_loss(latent, x_q))
        x_q = x + (x_q - x).detach()
        return x_q, quant_parts, unused_codes, embed_ind.view(*x.shape[:-1])

    def embed_code(self, embed_id: torch.Tensor) -> torch.Tensor:
        return F.embedding(embed_id, self.get_code_embs())

    def init_codebook(self, x: torch.Tensor, device: torch.device) -> torch.Tensor:
        kmeans = KMeans(n_clusters=self.n_embed, n_init="auto").fit(x.detach().cpu().numpy())
        centers = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32, device=device)
        if distributed.is_initialized():
            distributed.broadcast(centers, 0)
        self._copy_init_embed(centers.clone())
        embed_ind = torch.argmin(self._distances(x), dim=-1).view(*x.shape[:-1])
        return x - self.embed_code(embed_ind)


class QincoVQLayer(VQLayer):
    """Level-0/base quantiser for QINCo; the two-segment drive lives in RQLayer."""

    def __init__(self, codebook_size, codebook_dim, beta=0.25, sk_epsilon=-1.0,
                 sk_iters=-1, distance=None, *, conditional=False, hidden=64):
        super().__init__(codebook_size, codebook_dim, beta, -1.0, -1, distance=distance)
        self.conditional = bool(conditional)
        self.cond = QincoLayer(self.n_embed, self.dim, hidden) if self.conditional else None

    def forward(self, x, infer_use_sk=False):
        raise RuntimeError("QINCo quantisation is driven by RQLayer's two-segment forward")

    def init_codebook(self, residual, device):
        """Traditional residual KMeans for the base table (issues 470/#670).

        Level 0 fits ``self.embed``; conditional levels fit their raw base
        table into ``cond.base``.  The fit and the subtraction use only the
        table rows: the conditional network does not participate, so the next
        level's KMeans sees the conventional RQ residual.
        """
        from sklearn.cluster import KMeans
        table = self.cond.base.weight if self.conditional else self.embed.weight
        kmeans = KMeans(n_clusters=self.n_embed, n_init="auto", random_state=42)
        centers = torch.tensor(kmeans.fit(residual.detach().cpu().numpy()).cluster_centers_,
                               dtype=torch.float32, device=device)
        if distributed.is_initialized():
            distributed.broadcast(centers, 0)
        table.data.copy_(centers)
        idx = torch.cdist(residual, table).argmin(-1)
        q = table[idx]
        return residual - q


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
        distance=None,
    ):
        super().__init__(codebook_size, codebook_dim, beta, sk_epsilon, sk_iters,
                         distance=distance)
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

        # The EMA variant has no gradient term for the entries: they move by the moving
        # average, so only the commitment term is scored, and its weight is beta.
        quant_parts = (commitment_loss(latent, x_q), None)
        x_q = x + (x_q - x).detach()
        return x_q, quant_parts, unused_codes, embed_ind.view(*x.shape[:-1])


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
        distance=None,
    ):
        super().__init__(codebook_size, codebook_dim, beta, sk_epsilon, sk_iters,
                         distance=distance)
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

    def __init__(self, config: Any, distance=None):
        super().__init__()
        self.config = config
        # One metric object for the whole residual stack; the levels share it.
        self.distance = distance if distance is not None else build_distance()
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
                layer = VQLayer(size, self.codebook_dim, self.vq_beta, epsilon, iterations,
                                distance=self.distance)
            elif self.vq_type == "ema":
                layer = EMAVQLayer(size, self.codebook_dim, self.vq_beta, epsilon, iterations,
                                   config.ema_decay, distance=self.distance)
            elif self.vq_type == "simvq":
                layer = SimVQLayer(size, self.codebook_dim, self.vq_beta, epsilon, iterations,
                                   config.fix_code_embs, distance=self.distance)
            elif self.vq_type == "qinco":
                layer = QincoVQLayer(size, self.codebook_dim, self.vq_beta, epsilon, iterations,
                                     distance=self.distance,
                                     conditional=(level > 0))
            else:
                raise ValueError(f"Unsupported vq_type: {self.vq_type}")
            layers.append(layer)
        self.vq_layers = nn.ModuleList(layers)

    def forward(
        self,
        x: torch.Tensor,
        infer_use_sk: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]:
        if self.vq_type == "qinco":
            return self._qinco_forward(x)
        quantized_x = torch.zeros(x.shape[0], self.codebook_dim, device=x.device)
        per_level_parts: list = []
        num_unused_codes = 0.0
        output = torch.empty(x.shape[0], self.codebook_num, dtype=torch.long, device=x.device)
        residual = x
        for level, vq_layer in enumerate(self.vq_layers):
            quant, quant_parts, unused, indices = vq_layer(residual, infer_use_sk)
            residual = residual - quant
            quantized_x = quantized_x + quant
            per_level_parts.append(quant_parts)
            num_unused_codes += unused
            output[:, level] = indices
        # The levels are reported, not summed: the scalar belongs to the loss module.
        return quantized_x, per_level_parts, num_unused_codes, output

    def init_codebook(self, x: torch.Tensor, device: torch.device) -> torch.Tensor:
        residual = x
        for vq_layer in self.vq_layers:
            residual = vq_layer.init_codebook(residual, device)
        return residual

    @staticmethod
    def _qinco_select(residual: torch.Tensor, v: torch.Tensor, level: int) -> torch.Tensor:
        """The shared no_grad integer selection with finite checks (issue 475)."""
        if not torch.isfinite(residual).all() or not torch.isfinite(v).all():
            raise RuntimeError(f"QINCo level {level}: non-finite residual/candidates")
        return torch.cdist(residual.unsqueeze(1), v).squeeze(1).argmin(-1)

    def _qinco_forward(self, x: torch.Tensor):
        latent = x.view(x.shape[0], self.codebook_dim)
        base = self.vq_layers[0]
        # Segment 1: no_grad integer indices (SID export reuses them).
        # The assignment follows the baseline rule: the layer's own _indices
        # (Sinkhorn at the last level where the config enables it, argmin
        # elsewhere); only the candidate distances differ from the baseline.
        with torch.no_grad():
            idxs = []
            residual = latent
            cumulative = torch.zeros_like(latent)
            for level, layer in enumerate(self.vq_layers):
                if level == 0:
                    distances = self.distance(residual, layer.get_code_embs())
                    idx = layer._indices(distances, infer_use_sk=False)
                else:
                    v = layer.cond.candidate_vectors(cumulative)
                    idx = self._qinco_select(residual, v, level)
                    if layer.use_sk:
                        centered = layer.center_distance(
                            torch.cdist(residual.unsqueeze(1), v).squeeze(1)).double()
                        q = layer.sinkhorn(centered, layer.sk_epsilon, layer.sk_iters)
                        if torch.isnan(q).any() or torch.isinf(q).any():
                            raise RuntimeError("Sinkhorn assignment returned NaN or infinity.")
                        idx = torch.argmax(q, dim=-1)
                idxs.append(idx)
                if level == 0:
                    q = torch.nn.functional.embedding(idx, layer.get_code_embs())
                else:
                    q = v[torch.arange(latent.shape[0], device=latent.device), idx]
                residual = residual - q
                cumulative = cumulative + q
        # Segment 2: differentiable cumulative reconstruction with the same
        # indices, following the QINCo paper (Eq 2-3, Appendix A.3, issue 483).
        # The code vectors are rebuilt without a straight-through truncation and
        # summed into the cumulative reconstruction; the next level's conditional
        # network reads that accumulated reconstruction, so every prefix error
        # trains the earlier codebooks and conditional networks. The base's common
        # quantisation terms stay on the residual to the original latent.
        cumulative = torch.zeros_like(latent)
        residual = latent
        per_level_parts = []
        prefixes = []
        for level, layer in enumerate(self.vq_layers):
            if level == 0:
                q = torch.nn.functional.embedding(idxs[0], base.get_code_embs())
            else:
                v = layer.cond.candidate_vectors(cumulative)
                q = v[torch.arange(latent.shape[0], device=latent.device), idxs[level]]
            # Issue #671: the author trains QINCo codebooks/conditional
            # networks through the prefix reconstruction sum only.  The local
            # codebook term is still reported as a value, but its codeword-side
            # gradient is detached so it cannot add a second training signal.
            per_level_parts.append(
                (commitment_loss(residual, q), codebook_loss(residual, q.detach())))
            cumulative = cumulative + q
            prefixes.append(cumulative)
            residual = latent - cumulative.detach()
        self.qinco_prefixes = prefixes
        self.qinco_latent = latent
        output = torch.stack(idxs, dim=1)
        # The decoder consumes the accumulated reconstruction through the base's
        # straight-through identity so the common reconstruction objective still
        # trains the encoder; the codebooks and conditional networks take their
        # gradient from the direct per-level prefixes above.
        decoder_input = latent + (cumulative - latent).detach()
        return decoder_input.view(x.shape), per_level_parts, 0, output
