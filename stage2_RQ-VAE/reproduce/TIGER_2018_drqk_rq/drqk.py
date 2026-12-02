"""Issue #354 group 6 (DRQ): continuous representation, frozen encoder, then per-level residual k-means.

The discrete fit runs once on the frozen encoder output of every item: level 1 clusters z, the residual
is re-clustered for level 2, and again for level 3. The codebooks are replaced by the k-means centroids,
so the exported SID is exactly what the saved checkpoint reproduces (encoder untouched during the fit).
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.cluster import KMeans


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
