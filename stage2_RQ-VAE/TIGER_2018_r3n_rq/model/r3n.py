"""R3-VAE (arXiv 2604.11440 §3.2-3.3, Eqs. 1-7): normalized-dot scoring.

1. A learnable reference vector r: alpha = (x.r)/(||r||^2+eps); the initial
   residual e0 = x - alpha*r.
2. Per-level scores s_k = (e.c_k)/(||e||*||c_k||) (the normalized dot product;
   zero norms use a fixed eps), softmax over the full 256-code codebook.
3. The Top-K raw softmax weights (no renormalisation) combine the codes:
   q_l = sum_{k in topK} w_k c_k; the next residual e = e - q_l; the
   reconstruction gradient flows through the continuous scoring path (no STE).
4. The SID index per level is the same score's argmax; the codebooks are
   KMeans-initialised on their training residual.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans

from losses.codebook import codebook_loss
from losses.commitment import commitment_loss

EPS = 1e-8


class R3NVQLayer(nn.Module):
    TOP_K = 4

    def __init__(self, codebook_size: int, codebook_dim: int, beta: float = 0.25):
        super().__init__()
        self.n_embed = int(codebook_size)
        self.dim = int(codebook_dim)
        self.beta = float(beta)
        self.embed = nn.Embedding(self.n_embed, self.dim)

    def get_code_embs(self) -> torch.Tensor:
        return self.embed.weight

    def scores(self, e: torch.Tensor) -> torch.Tensor:
        ne = e.norm(dim=-1, keepdim=True).clamp_min(EPS)
        codes = self.get_code_embs()
        nc = codes.norm(dim=-1).clamp_min(EPS).unsqueeze(0)
        return (e @ codes.t()) / (ne * nc)

    def forward(self, e: torch.Tensor):
        residual = e.view(-1, self.dim)
        s = self.scores(residual)
        w = F.softmax(s, dim=-1)
        idx = s.argmax(-1)
        k = min(self.TOP_K, self.n_embed)
        top = torch.topk(w, k, dim=-1)
        q = (self.get_code_embs()[top.indices] * top.values.unsqueeze(-1)).sum(1)
        used = F.one_hot(idx, self.n_embed).sum(0)
        unused = int((used == 0).sum().item())
        parts = (commitment_loss(residual, q), codebook_loss(residual, q))
        return q, parts, unused, idx

    def init_codebook(self, residual: torch.Tensor, device) -> torch.Tensor:
        kmeans = KMeans(n_clusters=self.n_embed, n_init="auto").fit(residual.detach().cpu().numpy())
        centers = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32, device=device)
        self.embed.weight.data.copy_(centers)
        idx = self.scores(residual).argmax(-1)
        return residual - self.get_code_embs()[idx]


class R3NRQLayer(nn.Module):
    def __init__(self, config, levels: int = 3):
        super().__init__()
        self.dim = int(config.codebook_dim)
        self.levels = levels
        self.ref = nn.Parameter(torch.randn(self.dim) / (self.dim ** 0.5))
        sizes = config.codebook_size
        if isinstance(sizes, int):
            sizes = [int(sizes)] * levels
        self.vq_layers = nn.ModuleList([
            R3NVQLayer(int(size), self.dim, float(config.beta)) for size in sizes])

    def _project(self, x: torch.Tensor) -> torch.Tensor:
        denom = self.ref.pow(2).sum().clamp_min(EPS)
        alpha = (x @ self.ref) / denom
        return x - alpha.unsqueeze(-1) * self.ref

    def forward(self, x: torch.Tensor, infer_use_sk: bool = False):
        residual = self._project(x.view(x.shape[0], self.dim))
        quantized = torch.zeros_like(residual)
        parts = []
        idxs = []
        unused = 0
        for level, layer in enumerate(self.vq_layers):
            q, level_parts, u, idx = layer(residual)
            parts.append(level_parts)
            unused += u
            idxs.append(idx)
            quantized = quantized + q
            residual = residual - q
        return quantized.view(x.shape), parts, unused, torch.stack(idxs, 1)

    def init_codebook(self, x: torch.Tensor, device) -> torch.Tensor:
        residual = self._project(x.view(x.shape[0], self.dim))
        for layer in self.vq_layers:
            residual = layer.init_codebook(residual, device)
        return residual
