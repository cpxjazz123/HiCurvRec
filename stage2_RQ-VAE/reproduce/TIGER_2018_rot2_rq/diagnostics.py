"""Per-level codebook diagnostics for the Rotation-Trick RQ-VAE (Issue #850).

The v2 skill records, at eval epochs, the active codes, perplexity and the
paper's Eq. (1) ``O_pi`` / ``K_eff`` computed with ``sigma2 = Var(Z)`` (the
per-level residual variance).  The rotation trick itself is not involved here:
the diagnostics read the same codebooks the forward uses.
"""
from __future__ import annotations

import torch


def overlap_rate(codebook: torch.Tensor, prior: torch.Tensor, sigma2: float) -> float:
    centers = codebook.detach().double()
    prior = prior.detach().double()
    distances = (centers[:, None, :] - centers[None, :, :]).pow(2).sum(-1)
    kernel = torch.exp(-distances / (4.0 * float(sigma2)))
    return float((prior[:, None] * prior[None, :] * kernel).sum())


def codebook_diagnostics(model, embeddings: torch.Tensor) -> dict:
    """Occupancy, perplexity and O_pi / K_eff on the residuals entering each level."""
    device = next(model.parameters()).device
    embeddings = embeddings.to(device)
    with torch.no_grad():
        residual = model.encoder(embeddings)
        levels = []
        for level, layer in enumerate(model.rq.vq_layers):
            distances = layer._distances(residual)
            indices = torch.argmin(distances, dim=-1)
            counts = torch.bincount(indices, minlength=layer.n_embed).double()
            prior = counts / counts.sum()
            entropy = -(prior[prior > 0] * prior[prior > 0].log()).sum()
            level_sigma2 = float(residual.var(dim=0, unbiased=False).mean())
            codebook = layer.get_code_embs()
            overlap = overlap_rate(codebook, prior, level_sigma2)
            levels.append({
                "level": level,
                "used_codes": int((counts > 0).sum()),
                "perplexity": float(entropy.exp()),
                "O_pi": overlap,
                "K_eff": float(1.0 / overlap),
                "sigma2": level_sigma2,
            })
            residual = residual - codebook[indices]
    return {"levels": levels, "sigma2": "per-level residual variance"}
