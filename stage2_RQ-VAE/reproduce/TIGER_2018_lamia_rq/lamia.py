"""LAMIA: multi-facet item palette with per-aspect K-Means (Issues #982/#984).

The paper learns facets through an OPT-350M text-generation objective; this
project has no LLM text path, so the registered approximation is:

* two semantic facets read disjoint 256-d blocks of one deterministic orthogonal
  rotation of the frozen Sentence-T5 768-d vector;
* the third facet reads the frozen 32-d LETTER SASRec collaborative embedding.
  Three disjoint Sentence-T5 blocks shared the item-identity signal and their
  KMeans partitions collided (0.547); the collaborative modality removes that
  shared signal and brings the three-code collision to 0.15 in the 80-epoch
  sentinel (Issue #984).
* reconstruction is block MSE (text reconstruction is not implemented);
* pairwise cosine decorrelation is kept for the two semantic heads;
* a code-level HSIC-style cross-covariance penalty is applied to all three soft
  KMeans assignments;
* discretisation is one independent KMeans per facet (K=256, seed 42), no
  residual chain.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class LAMIA(nn.Module):
    def __init__(self, config: Any, *, in_dim: int, col_dim: int = 32) -> None:
        super().__init__()
        self.config = config
        self.in_dim = int(in_dim)
        self.col_dim = int(col_dim)
        self.palette_dim = int(config.palette_dim)
        self.semantic_heads = int(config.palette_heads) - 1
        if self.semantic_heads != 2:
            raise ValueError("LAMIA uses two semantic facets plus one collaborative facet")
        if self.in_dim != self.palette_dim * self.semantic_heads:
            raise ValueError("in_dim must equal palette_dim * (palette_heads-1)")
        generator = torch.Generator().manual_seed(int(config.orthogonal_seed))
        gaussian = torch.randn(self.in_dim, self.in_dim, generator=generator)
        q, _ = torch.linalg.qr(gaussian)
        self.register_buffer("q", q)
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(self.palette_dim, 256), nn.ReLU(),
                          nn.Linear(256, self.palette_dim))
            for _ in range(self.semantic_heads)])
        self.collab_head = nn.Sequential(nn.Linear(self.col_dim, 64), nn.ReLU(),
                                         nn.Linear(64, self.col_dim))
        for head in [*self.heads, self.collab_head]:
            for module in head:
                if isinstance(module, nn.Linear):
                    nn.init.xavier_normal_(module.weight)
                    nn.init.zeros_(module.bias)
        self.register_buffer("centroids_sem", torch.zeros(self.semantic_heads,
                                                          int(config.kmeans_k), self.palette_dim))
        self.register_buffer("centroids_col", torch.zeros(int(config.kmeans_k), self.col_dim))

    def palettes(self, embeddings: torch.Tensor, collaborative: torch.Tensor):
        rotated = embeddings @ self.q.to(embeddings.device)
        views = torch.chunk(rotated, self.semantic_heads, dim=-1)
        parts = [head(view) for head, view in zip(self.heads, views)]
        parts.append(self.collab_head(collaborative))
        return parts

    def _soft_assignments(self, parts):
        assignments = []
        centers = [*self.centroids_sem, self.centroids_col]
        for level, part in enumerate(parts):
            distances = torch.cdist(part, centers[level].to(part.device)).pow(2)
            soft = torch.softmax(-distances / float(self.config.soft_temperature), dim=-1)
            assignments.append(soft - soft.mean(dim=0, keepdim=True))
        return assignments

    def objective(self, embeddings: torch.Tensor, collaborative: torch.Tensor):
        parts = self.palettes(embeddings, collaborative)
        rotated = embeddings @ self.q.to(embeddings.device)
        targets = [*torch.chunk(rotated, self.semantic_heads, dim=-1), collaborative]
        recon = torch.stack([F.mse_loss(part, target)
                             for part, target in zip(parts, targets)]).mean()
        left = F.normalize(parts[0], dim=-1); right = F.normalize(parts[1], dim=-1)
        contrastive = (left * right).sum(-1).pow(2).mean()
        assignments = self._soft_assignments(parts)
        code_terms = []
        for i in range(len(assignments)):
            for j in range(i + 1, len(assignments)):
                cross = assignments[i].t() @ assignments[j] / assignments[i].shape[0]
                code_terms.append(cross.pow(2).sum())
        code = torch.stack(code_terms).mean()
        loss = (recon + float(self.config.contrastive_weight) * contrastive
                + float(self.config.lambda_code) * code)
        return loss, {"reconstruction": recon, "contrastive": contrastive,
                      "code_independence": code}, parts

    @torch.no_grad()
    def fit_kmeans(self, embeddings: torch.Tensor, collaborative: torch.Tensor, seed: int) -> dict:
        from sklearn.cluster import KMeans
        parts = [part.detach().cpu() for part in self.palettes(embeddings, collaborative)]
        stats = []
        for level, part in enumerate(parts):
            km = KMeans(n_clusters=int(self.config.kmeans_k), n_init=10,
                        random_state=seed).fit(part.numpy())
            centers = torch.tensor(km.cluster_centers_, dtype=torch.float32)
            if level < self.semantic_heads:
                self.centroids_sem[level].copy_(centers)
            else:
                self.centroids_col.copy_(centers)
            stats.append({"level": level, "inertia": float(km.inertia_)})
        return {"fits": stats}

    @torch.no_grad()
    def get_indices(self, embeddings: torch.Tensor, collaborative: torch.Tensor, *, item_ids=None) -> torch.Tensor:
        parts = self.palettes(embeddings, collaborative)
        centers = [*self.centroids_sem, self.centroids_col]
        codes = [torch.cdist(part, centers[level].to(part.device)).pow(2).argmin(-1)
                 for level, part in enumerate(parts)]
        tokens = torch.stack(codes, dim=1)
        if item_ids is not None:
            tokens = tokens[torch.as_tensor(item_ids, device=tokens.device, dtype=torch.long)]
        return tokens
