"""Issue #354 group 6 (DRQ): continuous representation, frozen encoder, then per-level residual k-means.

The discrete fit runs once on the frozen encoder output of every item: level 1 clusters z, the residual
is re-clustered for level 2, and again for level 3. The codebooks are replaced by the k-means centroids,
so the exported SID is exactly what the saved checkpoint reproduces (encoder untouched during the fit).
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.cluster import KMeans


def continuous_reconstruction(model, embeddings: torch.Tensor) -> torch.Tensor:
    """DRQ stage 1: decoder(encoder(x)) with no quantizer in the graph.

    The paper trains the continuous VAE with L = ||x - D(E(x))||^2 (plus an
    optional contrastive term, lambda=0 in the base DRQ-VAE).  The RQ stack is
    only used after training by ``residual_kmeans_refit``.
    """
    return model.decoder(model.encoder(embeddings))


def overlap_rate(codebook: torch.Tensor, prior: torch.Tensor,
                 sigma2: float) -> torch.Tensor:
    """Paper Eq. (1): O_pi = sum_ij pi_i pi_j exp(-||c_i-c_j||^2 / (4 sigma^2))."""
    c = codebook.detach().double()
    pi = prior.detach().double()
    dist2 = (c[:, None, :] - c[None, :, :]).pow(2).sum(-1)
    kernel = torch.exp(-dist2 / (4.0 * float(sigma2)))
    return (pi[:, None] * pi[None, :] * kernel).sum()


def effective_codebook_size(codebook: torch.Tensor, prior: torch.Tensor,
                            sigma2: float) -> torch.Tensor:
    """Paper definition: K_eff = 1 / O_pi."""
    return 1.0 / overlap_rate(codebook, prior, sigma2)


def residual_kmeans_refit(model, embeddings: torch.Tensor, seed: int = 42) -> dict:
    device = next(model.parameters()).device
    embeddings = embeddings.to(device)
    with torch.no_grad():
        z = model.encoder(embeddings)
    residual = z.clone()
    report = []
    for level, layer in enumerate(model.rq.vq_layers):
        centers = KMeans(n_clusters=layer.n_embed, n_init=1, random_state=seed + level,
                         max_iter=300).fit(residual.detach().cpu().numpy()).cluster_centers_
        centers_t = torch.tensor(centers, dtype=residual.dtype, device=device)
        layer.embed.weight.data.copy_(centers_t)
        idx = torch.argmin(layer._distances(residual), dim=-1)
        picked = layer.embed.weight[idx]
        residual = residual - picked
        report.append({"level": level, "centroids": int(centers_t.shape[0]),
                       "residual_norm_mean": float(residual.norm(dim=-1).mean())})
    return {"levels": report, "seed": seed}
