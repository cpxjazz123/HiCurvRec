"""Issue #511: Moebius residual quantization with tangent-Euclidean selection.

Selection/KMeans run on the tangent vectors with the plain Euclidean metric
(the unchanged ``VQLayer``), so curvature cannot distort the codebooks.  The
quantization loss is evaluated on the same-value residual built with
``c.detach()``: forward numbers are identical, ``d quant_loss / d alpha = 0``,
while encoder and codebook gradients are preserved.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

import mobiusq as MQ
from curvature import add_c, exp0, log0
from .layers import VQLayer


class MobiusRQLayer(nn.Module):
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
            if self.vq_type != "vq":
                raise ValueError("issue #511 supports only the frozen Euclidean 'vq' layers")
            layers.append(VQLayer(size, self.codebook_dim, self.vq_beta, epsilon, iterations))
        self.vq_layers = nn.ModuleList(layers)

    @staticmethod
    def _curvatures(curvatures: torch.Tensor | None, like: torch.Tensor) -> torch.Tensor:
        if curvatures is None:
            return torch.zeros(MQ.PARTS, dtype=like.dtype, device=like.device)
        return curvatures.to(dtype=like.dtype, device=like.device)

    def _tangent(self, z: torch.Tensor, c: torch.Tensor):
        parts = MQ.split_parts(z)
        compressed = [MQ.tangent_compress(parts[m], c[m]) for m in range(MQ.PARTS)]
        points = [exp0(compressed[m], c[m]) for m in range(MQ.PARTS)]
        return compressed, points

    @staticmethod
    def _residual(level: int, first, points, previous, c: torch.Tensor):
        if level == 0:
            return first
        return [log0(add_c(-previous[m], points[m], c[m]), c[m]) for m in range(MQ.PARTS)]

    def _assemble(self, level: int, u_cat: torch.Tensor, codes: torch.Tensor,
                  previous, c: torch.Tensor):
        q = u_cat + (codes - u_cat).detach()
        parts = MQ.split_parts(q)
        compressed = [MQ.tangent_compress(parts[m], c[m]) for m in range(MQ.PARTS)]
        step = [exp0(compressed[m], c[m]) for m in range(MQ.PARTS)]
        if level == 0:
            return step
        return [add_c(previous[m], step[m], c[m]) for m in range(MQ.PARTS)]

    def forward(self, x: torch.Tensor, curvatures: torch.Tensor | None = None,
                infer_use_sk: bool = False):
        c = self._curvatures(curvatures, x)
        c_detached = c.detach()
        first_c, points_c = self._tangent(x, c)
        first_n, points_n = self._tangent(x, c_detached)
        previous_c = None
        previous_n = None
        total_quant: torch.Tensor | float = 0.0
        unused_codes = 0.0
        tokens = []
        for level, vq_layer in enumerate(self.vq_layers):
            u_c = self._residual(level, first_c, points_c, previous_c, c)
            u_n = self._residual(level, first_n, points_n, previous_n, c_detached)
            u_cat = MQ.join_parts(u_c)
            u_noc = MQ.join_parts(u_n)
            _, quant_loss, unused, indices = vq_layer(u_noc, infer_use_sk)
            codes = vq_layer.embed_code(indices)
            # Selection and codebook loss use the c-detached residual; the
            # recurrence keeps the c pathway through the non-detached part.
            previous_c = self._assemble(level, u_cat, codes, previous_c, c)
            previous_n = self._assemble(level, u_noc, codes, previous_n, c_detached)
            total_quant = total_quant + quant_loss
            unused_codes += unused
            tokens.append(indices)
        z_hat = MQ.join_parts([log0(previous_c[m], c[m]) for m in range(MQ.PARTS)])
        token_matrix = torch.stack(tokens, dim=1)
        return z_hat, total_quant / self.codebook_num, unused_codes, token_matrix

    @torch.no_grad()
    def init_codebook(self, x: torch.Tensor, device: torch.device,
                      curvatures: torch.Tensor | None = None) -> torch.Tensor:
        c = self._curvatures(curvatures, x)
        first, points = self._tangent(x, c)
        previous = None
        for level, vq_layer in enumerate(self.vq_layers):
            u = self._residual(level, first, points, previous, c)
            u_cat = MQ.join_parts(u)
            residual = vq_layer.init_codebook(u_cat, device)
            codes = u_cat - residual
            previous = self._assemble(level, u_cat, codes, previous, c)
        return MQ.join_parts([log0(previous[m], c[m]) for m in range(MQ.PARTS)])

    @torch.no_grad()
    def geometry_stats(self, x: torch.Tensor,
                       curvatures: torch.Tensor | None = None) -> dict:
        c = self._curvatures(curvatures, x)
        first, points = self._tangent(x, c)
        tangent = [first[m].norm(dim=-1) for m in range(MQ.PARTS)]
        manifold = [points[m].norm(dim=-1) for m in range(MQ.PARTS)]
        return {
            "tangent_mean": [float(v.mean()) for v in tangent],
            "tangent_max": [float(v.max()) for v in tangent],
            "manifold_mean": [float(v.mean()) for v in manifold],
            "manifold_max": [float(v.max()) for v in manifold],
        }
