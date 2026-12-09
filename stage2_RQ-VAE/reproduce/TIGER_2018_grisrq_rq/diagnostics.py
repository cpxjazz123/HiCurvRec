"""Per-level SimVQ/SimRQ diagnostics for Issue #910.

sigma^2 = 1.0 * Var(Z) is measured on the encoder latent Z; SimVQ codebooks are
Euclidean reparameterised bases, so O_pi uses Euclidean codeword distances.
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
        "O_pi": max(row["O_pi"] for row in levels),
        "K_eff": min(row["K_eff"] for row in levels),
        "collision": float(1.0 - unique / len(token_matrix)),
        "raw_unique": unique,
        "items": int(len(token_matrix)),
    }


@torch.no_grad()
def popularity_diagnostics(tokens: torch.Tensor, pop_bar: torch.Tensor) -> dict:
    """PAT's direct metrics: popularity-weighted token entropy and concentration.

    ``p_{l,k} = sum_i pop_i 1[s_i^(l)=k] / sum_i pop_i`` over the full item set;
    the top-20% share follows the paper's exposure statistic.
    """
    tokens = tokens.to(torch.long)
    pop_bar = pop_bar.to(torch.float64)
    total = float(pop_bar.sum())
    if total <= 0:
        raise ValueError("popularity weights must sum to a positive value")
    levels = []
    for level in range(tokens.shape[1]):
        mass = torch.zeros(int(tokens[:, level].max()) + 1, dtype=torch.float64,
                           device=tokens.device)
        mass.scatter_add_(0, tokens[:, level], pop_bar)
        size = mass.numel()
        p = mass / total
        positive = p[p > 0]
        entropy = float(-(positive * positive.log()).sum())
        ordered, _ = torch.sort(p, descending=True)
        top_k = max(1, int(round(0.2 * size)))
        levels.append({
            "level": level,
            "entropy": entropy,
            "perplexity": float(torch.exp(torch.tensor(entropy))),
            "top20_share": float(ordered[:top_k].sum()),
        })
    return {
        "levels": levels,
        "entropy": [row["entropy"] for row in levels],
        "perplexity": [row["perplexity"] for row in levels],
        "top20_share": [row["top20_share"] for row in levels],
    }
