"""Post-refit DRQ codebook diagnostics for Issue #862.

The paper's Eq. (1) uses ``sigma2 = 1.0 * Var(Z)`` on the frozen encoder
latent; the codebook is the residual K-Means centroid table at each level and
the prior is the empirical assignment frequency.  The function reads the
post-refit tables, so it is called after ``residual_kmeans_refit``.
"""
from __future__ import annotations

import numpy as np
import torch

import drqk


@torch.no_grad()
def codebook_diagnostics(model, embeddings: torch.Tensor) -> dict:
    raw = model.module if hasattr(model, "module") else model
    was_training = raw.training
    raw.eval()
    device = next(raw.parameters()).device
    embeddings = embeddings.to(device)
    latent = raw.encoder(embeddings)
    # Paper Section 4.3: inject standard Gaussian noise with sigma^2 = Var(Z).
    sigma2 = float(latent.var(dim=0, unbiased=False).mean())
    residual = latent
    levels = []
    tokens = []
    for level, layer in enumerate(raw.rq.vq_layers):
        codebook = layer.get_code_embs()
        distances = layer._distances(residual)
        indices = torch.argmin(distances, dim=-1)
        tokens.append(indices)
        counts = torch.bincount(indices, minlength=layer.n_embed).double()
        prior = counts / counts.sum()
        entropy = -(prior[prior > 0] * prior[prior > 0].log()).sum()
        overlap = drqk.overlap_rate(codebook, prior, sigma2)
        levels.append({
            "level": level,
            "used_codes": int((counts > 0).sum()),
            "perplexity": float(entropy.exp()),
            "O_pi": float(overlap),
            "K_eff": float(1.0 / overlap),
            "sigma2": sigma2,
        })
        residual = residual - codebook[indices]
    token_matrix = torch.stack(tokens, dim=1).cpu().numpy().astype(np.int64)
    unique = int(len(np.unique(token_matrix, axis=0)))
    if was_training:
        raw.train()
    return {
        "levels": levels,
        "sigma2": sigma2,
        "sigma2_mode": "1.0*Var(Z)",
        "active_codes": [row["used_codes"] for row in levels],
        "perplexity": [row["perplexity"] for row in levels],
        "O_pi_per_level": [row["O_pi"] for row in levels],
        "K_eff_per_level": [row["K_eff"] for row in levels],
        "O_pi": max(row["O_pi"] for row in levels),
        "K_eff": min(row["K_eff"] for row in levels),
        "collision": float(1.0 - unique / len(token_matrix)),
        "raw_unique": unique,
        "items": int(len(token_matrix)),
        "level_metrics": levels,
    }
