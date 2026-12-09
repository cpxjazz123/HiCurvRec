"""LAMIA: multi-facet item palette with per-aspect K-Means (Issue #982).

Paper: arXiv:2409.07276v3 (``reprodce_data/md/31_LAMIA.md``). The public paper
learns the palette through an OPT-350M text-generation objective; this project
has no LLM text path, so the registered approximation is:

* frozen Sentence-T5 768-d item embedding -> ``L=3`` parallel linear palette
  heads, each producing a 768-d facet;
* reconstruction ``mean_l MSE(p_l, e)`` replaces the text reconstruction;
* pairwise cosine decorrelation ``mean_{l<m} mean_i cos(p_l,i,p_m,i)^2``
  replaces the paper's contrastive objective;
* training-free discretisation: one independent K-Means (K=256, seed 42) per
  facet, no residual subtraction and no shared/sequential codebook.

Only 1/80-epoch diagnostics are run in this Issue; no formal Stage2/Stage3.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class LAMIA(nn.Module):
    def __init__(self, config: Any, *, in_dim: int) -> None:
        super().__init__()
        self.config = config
        self.in_dim = int(in_dim)
        self.palette_dim = int(config.palette_dim)
        if self.in_dim != self.palette_dim * int(config.palette_heads):
            raise ValueError("in_dim must equal palette_dim * palette_heads")
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(self.palette_dim, 256), nn.ReLU(),
                          nn.Linear(256, self.palette_dim))
            for _ in range(int(config.palette_heads))])
        for head in self.heads:
            for module in head:
                if isinstance(module, nn.Linear):
                    nn.init.xavier_normal_(module.weight)
                    nn.init.zeros_(module.bias)
        self.register_buffer("centroids", torch.zeros(int(config.palette_heads),
                                                      int(config.kmeans_k), self.palette_dim))

    def palettes(self, embeddings: torch.Tensor) -> list[torch.Tensor]:
        views = torch.chunk(embeddings, len(self.heads), dim=-1)
        return [head(view) for head, view in zip(self.heads, views)]

    def objective(self, embeddings: torch.Tensor):
        parts = self.palettes(embeddings)
        # Facet targets are the three disjoint 256-d blocks of the 768-d
        # Sentence-T5 vector (registered approximation for the paper's three
        # text/modality facets).
        targets = torch.chunk(embeddings, len(parts), dim=-1)
        recon = torch.stack([F.mse_loss(part, target)
                             for part, target in zip(parts, targets)]).mean()
        normalized = [F.normalize(part, dim=-1) for part in parts]
        pairs = []
        for left in range(len(normalized)):
            for right in range(left + 1, len(normalized)):
                pairs.append((normalized[left] * normalized[right]).sum(-1).pow(2).mean())
        decor = torch.stack(pairs).mean()
        loss = recon + float(self.config.contrastive_weight) * decor
        return loss, {"reconstruction": recon, "contrastive": decor}, parts

    @torch.no_grad()
    def fit_kmeans(self, embeddings: torch.Tensor, seed: int) -> dict:
        from sklearn.cluster import KMeans
        parts = [part.detach().cpu() for part in self.palettes(embeddings)]
        stats = []
        for level, part in enumerate(parts):
            km = KMeans(n_clusters=int(self.config.kmeans_k), n_init=10, random_state=seed).fit(part.numpy())
            centers = torch.tensor(km.cluster_centers_, dtype=torch.float32)
            self.centroids[level].copy_(centers)
            stats.append({"level": level, "inertia": float(km.inertia_)})
        return {"fits": stats}

    @torch.no_grad()
    def get_indices(self, embeddings: torch.Tensor, *, item_ids=None) -> torch.Tensor:
        parts = self.palettes(embeddings)
        codes = []
        for level, part in enumerate(parts):
            centers = self.centroids[level].to(part.device)
            codes.append(torch.cdist(part, centers).pow(2).argmin(-1))
        tokens = torch.stack(codes, dim=1)
        if item_ids is not None:
            tokens = tokens[torch.as_tensor(item_ids, device=tokens.device, dtype=torch.long)]
        return tokens
