"""Per-level GHRQ-VAE diagnostics for Issue #907.

sigma^2 = 1.0 * Var(Z) is measured on the encoder latent Z.  O_pi uses the
mechanism's geodesic codebook distance on the Poincare ball (c=1), matching the
quantizer's hard selection rule.
"""
from __future__ import annotations

import numpy as np
import torch

from model.ghrq import (
    exp_map0,
    mobius_add,
    pairwise_hyperbolic_distance_sq,
    project,
)


@torch.no_grad()
def codebook_diagnostics(model, embeddings: torch.Tensor) -> dict:
    raw = model.module if hasattr(model, "module") else model
    was_training = raw.training
    raw.eval()
    device = next(raw.parameters()).device
    embeddings = embeddings.to(device)
    encoded = raw.encoder(embeddings)
    sigma2 = float(encoded.var(dim=0, unbiased=False).mean())
    residual = exp_map0(encoded, 1.0)
    tokens = []
    levels = []
    for level, layer in enumerate(raw.rq.vq_layers):
        codebook = layer.get_code_embs()
        indices = pairwise_hyperbolic_distance_sq(
            residual.reshape(-1, layer.dim), codebook, 1.0).argmin(-1)
        tokens.append(indices.view(residual.shape[:-1]))
        prior = torch.bincount(indices, minlength=layer.codebook_size).double()
        prior = prior / prior.sum()
        entropy = -(prior[prior > 0] * prior[prior > 0].log()).sum()
        pairwise = pairwise_hyperbolic_distance_sq(codebook, codebook, 1.0)
        kernel = torch.exp(-pairwise.double() / (4.0 * float(sigma2)))
        overlap = (prior[:, None] * prior[None, :] * kernel).sum()
        levels.append({
            "level": level,
            "used_codes": int((prior > 0).sum()),
            "perplexity": float(entropy.exp()),
            "O_pi": float(overlap),
            "K_eff": float(1.0 / overlap),
            "sigma2": sigma2,
        })
        code = codebook[indices]
        residual = project(mobius_add(-code, residual.reshape(-1, layer.dim), 1.0),
                           1.0).view_as(residual)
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
    }
