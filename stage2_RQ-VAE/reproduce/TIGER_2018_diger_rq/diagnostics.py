"""Per-level DIGER diagnostics for Issue #911.

sigma^2 = 1.0 * Var(Z) is measured on the encoder latent Z. DIGER's codebook is
Euclidean; the learned sigma of each level is reported alongside O_pi/K_eff.
"""
from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def codebook_diagnostics(model, embeddings: torch.Tensor) -> dict:
    raw = model.module if hasattr(model, "module") else model
    was_training = raw.training
    raw.eval()
    device = next(raw.parameters()).device
    embeddings = embeddings.to(device)
    encoded = raw.encoder(embeddings)
    sigma2 = float(encoded.var(dim=0, unbiased=False).mean())
    tokens = raw.get_indices(embeddings)
    levels = []
    for level, layer in enumerate(raw.rq.vq_layers):
        indices = tokens[:, level]
        counts = torch.bincount(indices, minlength=layer.n_embed).double()
        prior = counts / counts.sum()
        entropy = -(prior[prior > 0] * prior[prior > 0].log()).sum()
        centers = layer.get_code_embs().double()
        dist2 = (centers[:, None, :] - centers[None, :, :]).pow(2).sum(-1)
        kernel = torch.exp(-dist2 / (4.0 * float(sigma2)))
        overlap = (prior[:, None] * prior[None, :] * kernel).sum()
        levels.append({
            "level": level,
            "used_codes": int((prior > 0).sum()),
            "perplexity": float(entropy.exp()),
            "O_pi": float(overlap),
            "K_eff": float(1.0 / overlap),
            "sigma": float(layer.mean_sigma()),
            "sigma_std": float(torch.pow(2.0, layer.mean_sigma())),
            "sigma2": sigma2,
        })
    token_matrix = tokens.cpu().numpy().astype(np.int64)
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
        "sigma_per_level": [row["sigma"] for row in levels],
        "O_pi": max(row["O_pi"] for row in levels),
        "K_eff": min(row["K_eff"] for row in levels),
        "collision": float(1.0 - unique / len(token_matrix)),
        "raw_unique": unique,
        "items": int(len(token_matrix)),
    }
