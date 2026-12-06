"""HypRQ-VAE quantizer (author models/hyper_vq.py + hyper_rq.py @ 1774564f).

Hyperbolic residual recursion:
  residual <- mobius_minus(residual, code)
  aggregate <- mobius_add(aggregate, code)
The level losses are returned as (commitment, codebook) pairs so the project
loss registry can apply the same mean and beta as the author.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.distributed as distributed
import torch.nn as nn
import torch.nn.functional as F

from .hyperbolic import PoincareBall


def _poinc_to_minsk(points: np.ndarray) -> np.ndarray:
    norm_sq = np.sum(points ** 2, axis=1, keepdims=True)
    factor = 2 / np.maximum(1 - norm_sq, 1e-15)
    out = np.zeros((points.shape[0], points.shape[1] + 1), dtype=np.float64)
    out[:, :-1] = factor * points
    out[:, -1] = (1 + norm_sq[:, 0]) / np.maximum(1 - norm_sq[:, 0], 1e-15)
    return out


def _minsk_to_poinc(points: np.ndarray) -> np.ndarray:
    return points[:, :-1] / np.maximum(1 + points[:, -1:], 1e-15)


def hyperbolic_centroid(points: np.ndarray) -> np.ndarray:
    minsk = _poinc_to_minsk(points)
    centroid = np.mean(minsk, axis=0)
    norm_sq = np.sum(centroid[:-1] ** 2) - centroid[-1] ** 2
    centroid = centroid / max(np.sqrt(abs(norm_sq)), 1e-15)
    return _minsk_to_poinc(centroid.reshape(1, -1))[0]


def hyp_kmeans(x: torch.Tensor, manifold: PoincareBall, n_clusters: int,
               iters: int = 100, tol: float = 1e-4) -> torch.Tensor:
    n = x.shape[0]
    if n_clusters > n:
        raise ValueError("n_clusters exceeds points")
    perm = torch.randperm(n, device=x.device)[:n_clusters]
    centroids = x[perm].clone()
    for _ in range(int(iters)):
        distances = torch.stack([manifold.dist(x, c) for c in centroids])
        labels = torch.argmin(distances, dim=0)
        new = []
        for k in range(n_clusters):
            cluster = x[labels == k]
            if len(cluster) > 0:
                mean = hyperbolic_centroid(cluster.detach().cpu().numpy())
                new.append(torch.as_tensor(mean, dtype=x.dtype, device=x.device))
            else:
                new.append(centroids[k])
        new = torch.stack(new)
        shift = torch.norm(new - centroids, dim=1).max().item()
        centroids = new
        if shift < tol:
            break
    return centroids


@torch.no_grad()
def sinkhorn_algorithm(distances: torch.Tensor, epsilon: float,
                       iterations: int) -> torch.Tensor:
    q = torch.exp(-distances / epsilon)
    b, k = q.shape
    q /= q.sum(-1, keepdim=True).sum(-2, keepdim=True)
    for _ in range(int(iterations)):
        q /= q.sum(0, keepdim=True)
        q /= k
        q /= q.sum(1, keepdim=True)
        q /= b
    q *= b
    return q


class HypVectorQuantizer(nn.Module):
    def __init__(self, n_e: int, e_dim: int, manifold: PoincareBall,
                 beta: float = 0.25, sk_epsilon: float = 0.0,
                 sk_iters: int = 0):
        super().__init__()
        self.manifold = manifold
        self.n_e = int(n_e)
        self.dim = int(e_dim)
        self.beta = float(beta)
        self.sk_epsilon = float(sk_epsilon)
        self.sk_iters = int(sk_iters)
        self.use_sk = self.sk_epsilon > 0 and self.sk_iters > 0
        self.embedding = nn.Embedding(self.n_e, self.dim)
        with torch.no_grad():
            self.embedding.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)
            self.embedding.weight.data.copy_(
                self.manifold.expmap0(self.embedding.weight.data))

    def get_codebook(self) -> torch.Tensor:
        return self.embedding.weight

    def _distances(self, latent: torch.Tensor) -> torch.Tensor:
        latent_norm = (latent ** 2).sum(1, keepdim=True)
        emb_norm = (self.embedding.weight ** 2).sum(1, keepdim=True).t()
        euclidean = torch.cdist(latent, self.embedding.weight) ** 2
        denom = ((1 - latent_norm) * (1 - emb_norm)).clamp_min(1e-15)
        return torch.acosh((1 + 2 * euclidean / denom).clamp_min(1 + 1e-12))

    @staticmethod
    def center_distance_for_constraint(d: torch.Tensor) -> torch.Tensor:
        middle = (d.max() + d.min()) / 2
        amplitude = d.max() - middle + 1e-5
        if not bool(amplitude > 0):
            raise ValueError("constant distance matrix")
        return (d - middle) / amplitude

    def init_emb(self, data: torch.Tensor) -> None:
        self.embedding.weight.data.copy_(hyp_kmeans(data, self.manifold, self.n_e))
        if distributed.is_initialized():
            distributed.broadcast(self.embedding.weight.data, 0)

    def forward(self, x: torch.Tensor, use_sk: bool = True):
        latent = x.view(-1, self.dim)
        d = self._distances(latent)
        if self.training and self.use_sk and use_sk:
            q = sinkhorn_algorithm(self.center_distance_for_constraint(d).double(),
                                   self.sk_epsilon, self.sk_iters)
            if torch.isnan(q).any() or torch.isinf(q).any():
                raise RuntimeError("Sinkhorn assignment returned NaN/infinity")
            indices = torch.argmax(q, dim=-1)
        else:
            indices = torch.argmin(d, dim=-1)
        unused = int((torch.bincount(indices, minlength=self.n_e) == 0).sum().item())
        x_q = self.embedding(indices).view(x.shape)
        commitment = F.mse_loss(x_q.detach(), x)
        codebook = F.mse_loss(x_q, x.detach())
        x_q = x + (x_q - x).detach()
        return x_q, (commitment, codebook), unused, indices.view(x.shape[:-1])


class HypResidualVectorQuantizer(nn.Module):
    def __init__(self, codebook_sizes, codebook_dim: int, manifold: PoincareBall,
                 beta: float = 0.25, sk_epsilon: float = 0.0, sk_iters: int = 0):
        super().__init__()
        self.manifold = manifold
        self.codebook_num = len(codebook_sizes)
        self.dim = int(codebook_dim)
        layers = []
        for level, size in enumerate(codebook_sizes):
            layers.append(HypVectorQuantizer(
                size, self.dim, manifold, beta=beta,
                sk_epsilon=sk_epsilon if level == self.codebook_num - 1 else 0.0,
                sk_iters=sk_iters if level == self.codebook_num - 1 else 0))
        self.vq_layers = nn.ModuleList(layers)

    def get_codebook(self) -> torch.Tensor:
        return torch.stack([layer.get_codebook() for layer in self.vq_layers])

    def forward(self, x: torch.Tensor, infer_use_sk: bool = False):
        quantized = torch.zeros_like(x)
        residual = x
        parts, indices = [], []
        unused_total = 0.0
        use_sk = (self.training and not infer_use_sk) or infer_use_sk
        for layer in self.vq_layers:
            code, part, unused, ind = layer(residual, use_sk=use_sk)
            residual = self.manifold.mobius_minus(residual, code)
            quantized = self.manifold.mobius_add(quantized, code)
            parts.append(part)
            indices.append(ind)
            unused_total += unused
        return quantized, parts, unused_total, torch.stack(indices, dim=-1)

    @torch.no_grad()
    def init_codebook(self, x: torch.Tensor) -> None:
        residual = x
        for layer in self.vq_layers:
            layer.init_emb(residual)
            d = layer._distances(residual)
            code = layer.embedding(torch.argmin(d, dim=-1))
            residual = self.manifold.mobius_minus(residual, code)
