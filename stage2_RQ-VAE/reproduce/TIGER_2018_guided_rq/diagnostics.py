"""Per-level Guided SID diagnostics for Issue #871.

Level 0 is forced to the trie-merge attribute bucket (the paper's guided code);
the residual levels are free RQ.  The paper's Eq. (1) diagnostics use
``sigma2 = Var(Z)`` on the encoder latent, so O_pi/K_eff are computed on each
level's codebook with the empirical assignment prior.
"""
from __future__ import annotations

import numpy as np
import torch


def overlap_rate(codebook: torch.Tensor, prior: torch.Tensor, sigma2: float) -> float:
    centers = codebook.detach().double()
    prior = prior.detach().double()
    dist2 = (centers[:, None, :] - centers[None, :, :]).pow(2).sum(-1)
    kernel = torch.exp(-dist2 / (4.0 * float(sigma2)))
    return float((prior[:, None] * prior[None, :] * kernel).sum())


@torch.no_grad()
def codebook_diagnostics(model, embeddings: torch.Tensor,
                         buckets: torch.Tensor) -> dict:
    raw = model.module if hasattr(model, "module") else model
    was_training = raw.training
    raw.eval()
    device = next(raw.parameters()).device
    embeddings = embeddings.to(device)
    buckets = buckets.to(device)
    latent = raw.encoder(embeddings)
    sigma2 = float(latent.var(dim=0, unbiased=False).mean())
    residual = latent
    tokens = []
    levels = []
    for level, layer in enumerate(raw.rq.vq_layers):
        if level == 0:
            indices = buckets
        else:
            indices = torch.argmin(layer._distances(residual), dim=-1)
        tokens.append(indices)
        codebook = layer.get_code_embs()
        counts = torch.bincount(indices, minlength=layer.n_embed).double()
        prior = counts / counts.sum()
        entropy = -(prior[prior > 0] * prior[prior > 0].log()).sum()
        overlap = overlap_rate(codebook, prior, sigma2)
        levels.append({
            "level": level,
            "guided": level == 0,
            "used_codes": int((counts > 0).sum()),
            "perplexity": float(entropy.exp()),
            "O_pi": overlap,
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
        "sigma2_mode": "Var(Z)",
        "active_codes": [row["used_codes"] for row in levels],
        "perplexity": [row["perplexity"] for row in levels],
        "O_pi_per_level": [row["O_pi"] for row in levels],
        "K_eff_per_level": [row["K_eff"] for row in levels],
        "O_pi": max(row["O_pi"] for row in levels),
        "K_eff": min(row["K_eff"] for row in levels),
        "collision": float(1.0 - unique / len(token_matrix)),
        "raw_unique": unique,
        "items": int(len(token_matrix)),
        "guided_level0_forced": True,
    }
