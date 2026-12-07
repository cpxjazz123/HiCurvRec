"""Per-level R3-VAE diagnostics for Issue #874.

R3 quantises by normalised dot-product ratings and mixes the Top-K=4 codewords
per level; the SID token is the argmax rating.  The v2 diagnostics use
sigma^2 = 1.0 * Var(Z) on the encoder latent, the empirical argmax prior and the
Euclidean codeword distance for O_pi/K_eff (the paper's Eq. (1) definition).
"""
from __future__ import annotations

import numpy as np
import torch

from r3 import mix_topk, rating_weights


def overlap_rate(codebook: torch.Tensor, prior: torch.Tensor, sigma2: float) -> float:
    centers = codebook.detach().double()
    prior = prior.detach().double()
    dist2 = (centers[:, None, :] - centers[None, :, :]).pow(2).sum(-1)
    kernel = torch.exp(-dist2 / (4.0 * float(sigma2)))
    return float((prior[:, None] * prior[None, :] * kernel).sum())


@torch.no_grad()
def codebook_diagnostics(model, embeddings: torch.Tensor) -> dict:
    raw = model.module if hasattr(model, "module") else model
    was_training = raw.training
    raw.eval()
    device = next(raw.parameters()).device
    embeddings = embeddings.to(device)
    latent = raw.encoder(embeddings)
    sigma2 = float(latent.var(dim=0, unbiased=False).mean())
    residual = latent
    tokens = []
    levels = []
    for level, layer in enumerate(raw.rq.vq_layers):
        _, weights = rating_weights(residual, layer.get_code_embs())
        indices = weights.argmax(-1)
        tokens.append(indices)
        codebook = layer.get_code_embs()
        counts = torch.bincount(indices, minlength=layer.n_embed).double()
        prior = counts / counts.sum()
        entropy = -(prior[prior > 0] * prior[prior > 0].log()).sum()
        overlap = overlap_rate(codebook, prior, sigma2)
        levels.append({
            "level": level,
            "used_codes": int((counts > 0).sum()),
            "perplexity": float(entropy.exp()),
            "O_pi": overlap,
            "K_eff": float(1.0 / overlap),
            "sigma2": sigma2,
        })
        residual = residual - mix_topk(weights, codebook)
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
