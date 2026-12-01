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
        code_embs = self.get_code_embs()
        return (
            latent.pow(2).sum(1, keepdim=True)
            - 2 * latent @ code_embs.t()
            + code_embs.pow(2).sum(1, keepdim=True).t()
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
        self.last_picked = x_q
        quant_loss = F.mse_loss(x_q, x.detach()) + self.beta * F.mse_loss(x, x_q.detach())
        x_q = x + (x_q - x).detach()
        return x_q, quant_loss, unused_codes, embed_ind.view(*x.shape[:-1])

    def embed_code(self, embed_id: torch.Tensor) -> torch.Tensor:
        return F.embedding(embed_id, self.get_code_embs())

    def _forward_two_pass(self, x: torch.Tensor, infer_use_sk: bool):
        """The author's QINCo.forward: no-grad selection, then a differentiable reconstruction.

        Stage 1 picks every level's index from the prefix-conditioned candidates with
        gradients disabled. Stage 2 rebuilds the vector level by level; each conditional
        step receives the previous differentiable reconstruction, so a later level's error
        reaches the earlier selected codewords through the conditional inputs.
        """
        batch = x.shape[0]
        indices = torch.empty(batch, self.codebook_num, dtype=torch.long, device=x.device)
        with torch.no_grad():
            xhat = torch.zeros_like(x)
            for level, layer in enumerate(self.vq_layers):
                residual = x - xhat
                if isinstance(layer, QincoVQLayer):
                    idx = layer.select(residual, xhat)
                    indices[:, level] = idx
                    xhat = xhat + layer.conditional(idx, xhat)
                else:
                    cost = layer._distances(residual)
                    idx = layer._indices(cost, infer_use_sk)
                    indices[:, level] = idx
                    xhat = xhat + F.embedding(idx, layer.get_code_embs()).view(x.shape)
        xhat = torch.zeros_like(x)
        level_reconstructions = []
        sum_quant_loss = 0.0
        num_unused = 0.0
        for level, layer in enumerate(self.vq_layers):
            if isinstance(layer, QincoVQLayer):
                quant = layer.conditional(indices[:, level], xhat)
            else:
                quant = F.embedding(indices[:, level], layer.get_code_embs()).view(x.shape)
            xhat = xhat + quant
            level_reconstructions.append(xhat)
        self.last_level_reconstructions = level_reconstructions
        return xhat, torch.zeros((), device=x.device), 0.0, indices

    def init_codebook(self, x: torch.Tensor, device: torch.device) -> torch.Tensor:
        kmeans = KMeans(n_clusters=self.n_embed, n_init="auto").fit(x.detach().cpu().numpy())
        centers = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32, device=device)
        if distributed.is_initialized():
            distributed.broadcast(centers, 0)
        self._copy_init_embed(centers.clone())
        embed_ind = torch.argmin(self._distances(x), dim=-1).view(*x.shape[:-1])
        return x - self.embed_code(embed_ind)


class QincoVQLayer(VQLayer):
    """QINCo v1 conditional residual quantizer (paper: Huijben et al., ICML 2024).

    The candidate set is produced for every (prefix, base codeword) pair::

        zqs = codebook[k]
        candidates = zqs + MLP_concat([zqs, xhat]) + sum_l block_l(...)

    so changing the prefix changes the relative geometry between candidates. The level's
    assignment compares the residual ``x - xhat`` with these conditional vectors through the
    baseline's Sinkhorn/distances interface, and the selected vector is the level's
    quantisation (residual update and SID export use the same index).
    """

    def __init__(
        self,
        codebook_size: int,
        codebook_dim: int,
        beta: float = 0.25,
        sk_epsilon: float = -1.0,
        sk_iters: int = -1,
        l_blocks: int = 2,
        hidden: int = 32,
    ):
        super().__init__(codebook_size, codebook_dim, beta, sk_epsilon, sk_iters)
        self.mlp_concat = nn.Linear(2 * self.dim, self.dim)
        self.residual_blocks = nn.ModuleList(
            nn.Sequential(
                nn.Linear(self.dim, int(hidden), bias=False),
                nn.ReLU(),
                nn.Linear(int(hidden), self.dim, bias=False),
            )
            for _ in range(int(l_blocks))
        )
        # Reference initialisation: the conditional linears keep PyTorch default init.

    def _candidates(self, xhat: torch.Tensor) -> torch.Tensor:
        """Conditional residual-space candidates ``(batch, K, dim)``."""
        zqs = self.embed.weight                                   # (K, dim)
        bs = xhat.shape[0]
        zqs_r = zqs.unsqueeze(0).expand(bs, -1, -1)
        xhat_r = xhat.unsqueeze(1).expand(-1, zqs.shape[0], -1)
        cc = torch.cat((zqs_r, xhat_r), dim=-1)
        q = zqs_r + self.mlp_concat(cc)
        for block in self.residual_blocks:
            q = q + block(q)
        return q

    def candidates(self, xhat: torch.Tensor) -> torch.Tensor:
        return self._candidates(xhat)

    def select(self, residual: torch.Tensor, xhat: torch.Tensor) -> torch.Tensor:
        """Stage-1 selection: nearest conditional candidate index (no gradients)."""
        with torch.no_grad():
            cost = ((residual.view(-1, self.dim).unsqueeze(1)
                     - self._candidates(xhat.view(-1, self.dim))) ** 2).sum(-1)
            return self._indices(cost, False)

    def conditional(self, index: torch.Tensor, xhat: torch.Tensor) -> torch.Tensor:
        """Stage-2 decode: the selected conditional vector, differentiable in ``xhat``."""
        candidates = self._candidates(xhat.view(-1, self.dim))
        picked = torch.gather(
            candidates, 1, index.view(-1, 1, 1).repeat(1, 1, self.dim)).squeeze(1)
        return picked.view(xhat.shape)

    def forward(
        self,
        residual: torch.Tensor,
        xhat: torch.Tensor,
        infer_use_sk: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
        latent = residual.view(-1, self.dim)
        prefix = xhat.view(-1, self.dim)
        candidates = self._candidates(prefix)                      # (bs, K, d)
        cost = ((latent.unsqueeze(1) - candidates) ** 2).sum(-1)   # (bs, K)
        embed_ind = self._indices(cost, infer_use_sk)
        onehot = F.one_hot(embed_ind, self.n_embed)
        used = onehot.sum(0)
        if distributed.is_initialized() and infer_use_sk is False and not getattr(self, "_skip_ddp_reduce", False):
            distributed.all_reduce(used, op=distributed.ReduceOp.SUM)
        unused_codes = int((used == 0).sum().item())
        picked = torch.gather(candidates, 1, embed_ind.unsqueeze(1).unsqueeze(-1).repeat(1, 1, self.dim)).squeeze(1)
        self.last_picked = picked.view(residual.shape)
        x_q = picked.view(residual.shape)
        quant_loss = F.mse_loss(x_q, residual.detach()) + self.beta * F.mse_loss(residual, x_q.detach())
        x_q = residual + (x_q - residual).detach()
        return x_q, quant_loss, unused_codes, embed_ind.view(*residual.shape[:-1])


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
            if self.vq_type == "vq" and level > 0:
                # Issue #388: the candidate path selects by minimum residual distance;
                # Sinkhorn is not applied to the conditional codebooks.
                layer = QincoVQLayer(size, self.codebook_dim, self.vq_beta, -1.0, -1)
            elif self.vq_type == "vq":
                layer = VQLayer(size, self.codebook_dim, self.vq_beta, epsilon, iterations)
            elif self.vq_type == "ema":
                layer = EMAVQLayer(size, self.codebook_dim, self.vq_beta, epsilon, iterations, config.ema_decay)
            elif self.vq_type == "simvq":
                layer = SimVQLayer(size, self.codebook_dim, self.vq_beta, epsilon, iterations, config.fix_code_embs)
            else:
                raise ValueError(f"Unsupported vq_type: {self.vq_type}")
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
        self.last_input = x
        if any(isinstance(layer, QincoVQLayer) for layer in self.vq_layers):
            return self._forward_two_pass(x, infer_use_sk)
        residual = x
        xhat = torch.zeros_like(x)
        reconstructed = torch.zeros_like(x)
        level_reconstructions = []
        for level, vq_layer in enumerate(self.vq_layers):
            if isinstance(vq_layer, QincoVQLayer):
                quant, quant_loss, unused, indices = vq_layer(residual, xhat, infer_use_sk)
            else:
                quant, quant_loss, unused, indices = vq_layer(residual, infer_use_sk)
            residual = residual - quant
            xhat = xhat + quant
            quantized_x = quantized_x + quant
            reconstructed = reconstructed + vq_layer.last_picked
            level_reconstructions.append(reconstructed)
            sum_quant_loss = sum_quant_loss + quant_loss
            num_unused_codes += unused
            output[:, level] = indices
        self.last_level_reconstructions = level_reconstructions
        return quantized_x, sum_quant_loss / self.codebook_num, num_unused_codes, output

    def _forward_two_pass(self, x: torch.Tensor, infer_use_sk: bool):
        """The author's QINCo.forward: no-grad selection, then a differentiable reconstruction.

        Stage 1 picks every level's index from the prefix-conditioned candidates with
        gradients disabled. Stage 2 rebuilds the vector level by level; each conditional
        step receives the previous differentiable reconstruction, so a later level's error
        reaches the earlier selected codewords through the conditional inputs.
        """
        batch = x.shape[0]
        indices = torch.empty(batch, self.codebook_num, dtype=torch.long, device=x.device)
        with torch.no_grad():
            xhat = torch.zeros_like(x)
            for level, layer in enumerate(self.vq_layers):
                residual = x - xhat
                if isinstance(layer, QincoVQLayer):
                    idx = layer.select(residual, xhat)
                    indices[:, level] = idx
                    xhat = xhat + layer.conditional(idx, xhat)
                else:
                    cost = layer._distances(residual)
                    idx = layer._indices(cost, infer_use_sk)
                    indices[:, level] = idx
                    xhat = xhat + F.embedding(idx, layer.get_code_embs()).view(x.shape)
        xhat = torch.zeros_like(x)
        level_reconstructions = []
        sum_quant_loss = 0.0
        num_unused = 0.0
        for level, layer in enumerate(self.vq_layers):
            if isinstance(layer, QincoVQLayer):
                quant = layer.conditional(indices[:, level], xhat)
            else:
                quant = F.embedding(indices[:, level], layer.get_code_embs()).view(x.shape)
            xhat = xhat + quant
            level_reconstructions.append(xhat)
        self.last_level_reconstructions = level_reconstructions
        return xhat, torch.zeros((), device=x.device), 0.0, indices

    def init_codebook(self, x: torch.Tensor, device: torch.device) -> torch.Tensor:
        residual = x
        for vq_layer in self.vq_layers:
            residual = vq_layer.init_codebook(residual, device)
        return residual
