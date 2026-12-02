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
        # two mean squared errors the term is made of. The raw code (no local
        # straight-through) leaves the residual chain's gradient intact (issue 502).
        quant_parts = (commitment_loss(latent, x_q), codebook_loss(latent, x_q))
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
            # Issue 508 (CoST paper Sec. 3.1): every residual level takes per-item
            # nearest-neighbour hard selections from the shared table in training,
            # validation and SID export alike, so the last level's batch-level
            # Sinkhorn is not used on this path.
            epsilon = -1.0
            iterations = -1
            if self.vq_type == "vq":
                layer = VQLayer(size, self.codebook_dim, self.vq_beta, epsilon, iterations,
                                distance=self.distance)
            elif self.vq_type == "ema":
                layer = EMAVQLayer(size, self.codebook_dim, self.vq_beta, epsilon, iterations,
                                   config.ema_decay, distance=self.distance)
            elif self.vq_type == "simvq":
                layer = SimVQLayer(size, self.codebook_dim, self.vq_beta, epsilon, iterations,
                                   config.fix_code_embs, distance=self.distance)
            else:
                raise ValueError(f"Unsupported vq_type: {self.vq_type}")
            layers.append(layer)
        self.vq_layers = nn.ModuleList(layers)
        # Issue 494: CoST paper Sec. 4.1 binds the three residual layers' code
        # vectors to one 256-entry table. The parameters are the SAME object, so
        # the optimiser sees the table once and every layer's quantisation loss
        # updates it; the per-layer selection rule and SID token namespace are
        # unchanged.
        for layer in self.vq_layers[1:]:
            layer.embed.weight = self.vq_layers[0].embed.weight

    @torch.no_grad()
    def _greedy_codes(self, latent: torch.Tensor, infer_use_sk: bool) -> torch.Tensor:
        codes = torch.empty(latent.shape[0], self.codebook_num, dtype=torch.long,
                            device=latent.device)
        residual = latent
        for level, vq_layer in enumerate(self.vq_layers):
            idx = vq_layer._indices(vq_layer._distances(residual), infer_use_sk)
            codes[:, level] = idx
            residual = residual - vq_layer.embed_code(idx)
        return codes

    @torch.no_grad()
    def _dedupe_triples(self, latent: torch.Tensor, codes: torch.Tensor,
                        item_ids: torch.Tensor, full_search: bool = False) -> torch.Tensor:
        """CoST paper Sec. 4.1 unique three-code assignment (issue 520).

        The greedy codes stay the first choice. Within this selection window the
        duplicate triples are resolved by stable item id: the first assignment is
        kept, and each later conflicting item takes the lowest-cost unoccupied
        triple with its level-0 code fixed, searching the level-1/2 candidates on
        the residuals recomputed from the changed prefix.
        """
        table = self.vq_layers[0].get_code_embs()
        K = int(table.shape[0])
        order = torch.argsort(item_ids)
        codes = codes.clone()
        seen = {}
        keys = codes[:, 0] * (K * K) + codes[:, 1] * K + codes[:, 2]
        ordered = order.tolist()
        conflict_rows = []
        for row in ordered:
            key = int(keys[row])
            if key in seen:
                conflict_rows.append(row)
            else:
                seen[key] = row
        if not conflict_rows:
            return codes
        # The full-triple cost of one item: every (q0, q1, q2) over the shared
        # table, the later residuals recomputed from the changed prefix.
        def _triple_cost(row_index: int, full: bool) -> torch.Tensor:
            latent_row = latent[row_index]
            d0 = self.distance(latent_row.unsqueeze(0), table).squeeze(0)      # (K,)
            if not full:
                # the fast path keeps the greedy level-0 code (bases are rarely
                # saturated at 4096 combinations); the export uses the full search
                d0 = torch.full_like(d0, float("inf"))
                d0[codes[row_index, 0]] = 0.0
            residual1 = latent_row.unsqueeze(0) - table                        # (K, D)
            d1 = self.distance(residual1, table)                               # (K, K)
            residual2 = residual1.unsqueeze(1) - table.unsqueeze(0)            # (K, K, D)
            d2 = self.distance(residual2.reshape(-1, residual2.shape[-1]), table).reshape(
                K, K, K)                                                       # (K, K, K)
            return d0.unsqueeze(1).unsqueeze(2) + d1.unsqueeze(2) + d2         # (K, K, K)

        occupied = torch.zeros(K, K, K, dtype=torch.bool, device=latent.device)
        for key in seen:
            occupied[key // (K * K), key % (K * K) // K, key % K] = True
        for row in conflict_rows:
            cost = _triple_cost(row, full_search)
            cost.masked_fill_(occupied, float("inf"))
            flat = int(cost.argmin())
            if not torch.isfinite(cost.reshape(-1)[flat]):
                # Issue 521: the greedy level-0 base is saturated; widen the search
                # to every available first code, the later residuals recomputed
                # from the changed prefix.
                cost = _triple_cost(row, True)
                cost.masked_fill_(occupied, float("inf"))
                if not torch.isfinite(cost).any():
                    raise RuntimeError(
                        "the shared table has no free three-code combination left "
                        "for item row %d" % row)
                flat = int(cost.argmin())
            i0, rem = divmod(flat, K * K)
            i1, i2 = divmod(rem, K)
            occupied[i0, i1, i2] = True
            codes[row, 0] = i0
            codes[row, 1] = i1
            codes[row, 2] = i2
        return codes

    def forward(
        self,
        x: torch.Tensor,
        infer_use_sk: bool = False,
        item_ids: torch.Tensor | None = None,
        dedupe_full: bool = False,
        forced_codes: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]:
        latent = x.view(x.shape[0], self.codebook_dim)
        if forced_codes is not None:
            # Issue 530: the window's optimiser step assigns every training item
            # once; the chunks receive those hard codes by id (stop-gradient).
            codes = forced_codes.to(device=latent.device, dtype=torch.long)
        else:
            codes = self._greedy_codes(latent, infer_use_sk)
            if item_ids is not None:
                codes = self._dedupe_triples(latent, codes, item_ids, full_search=dedupe_full)
        # The objectives are scored on the final (possibly re-selected) codes: the
        # per-level residual, the commitment/codebook pair, and the accumulated
        # hard code whose single straight-through feeds the decoder (issues 502/520).
        quantized_x = torch.zeros_like(latent)
        residual = latent
        per_level_parts: list = []
        used_total = torch.zeros(self.vq_layers[0].n_embed, dtype=torch.long,
                                 device=latent.device)
        for level, vq_layer in enumerate(self.vq_layers):
            idx = codes[:, level]
            q = vq_layer.embed_code(idx)
            per_level_parts.append((commitment_loss(residual, q), codebook_loss(residual, q)))
            used_total = used_total + torch.bincount(idx, minlength=vq_layer.n_embed)
            quantized_x = quantized_x + q
            residual = residual - q.detach()
        num_unused_codes = int((used_total == 0).sum().item())
        quantized_x = x + (quantized_x.view(x.shape) - x).detach()
        return quantized_x, per_level_parts, num_unused_codes, codes

    def init_codebook(self, x: torch.Tensor, device: torch.device) -> torch.Tensor:
        # Issue 494: the shared table gets one KMeans initialisation (the first
        # level); the later levels reuse it and only update the residual.
        residual = self.vq_layers[0].init_codebook(x, device)
        for vq_layer in self.vq_layers[1:]:
            embed_ind = torch.argmin(vq_layer._distances(residual), dim=-1)
            residual = residual - vq_layer.embed_code(embed_ind)
        return residual
