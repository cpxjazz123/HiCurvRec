"""Per-level QINCo codebook diagnostics for Issue #852.

The v2 skill records, at short-run eval epochs, the active codes, perplexity
and the paper's Eq. (1) ``O_pi`` / ``K_eff`` with ``sigma2 = Var(Z)``.  For the
conditional levels the codebook is an implicit function of the previous
reconstruction, so there is no single shared codebook; the overlap is measured
on the level's base codeword table (the ``c`` input of every candidate) while
the selection prior is the empirical distribution of the selected candidates.
That proxy is stated in the evidence instead of being presented as the
unconditional paper codebook.
"""
from __future__ import annotations

import torch


def overlap_rate(codebook: torch.Tensor, prior: torch.Tensor, sigma2: float) -> float:
    centers = codebook.detach().double()
    prior = prior.detach().double()
    distances = (centers[:, None, :] - centers[None, :, :]).pow(2).sum(-1)
    kernel = torch.exp(-distances / (4.0 * float(sigma2)))
    return float((prior[:, None] * prior[None, :] * kernel).sum())


@torch.no_grad()
def codebook_diagnostics(model, embeddings: torch.Tensor) -> dict:
    """Occupancy, perplexity and O_pi / K_eff over the real QINCo selection path."""
    raw = model.module if hasattr(model, "module") else model
    was_training = raw.training
    raw.eval()
    device = next(raw.parameters()).device
    embeddings = embeddings.to(device)
    latent = raw.encoder(embeddings)
    residual = latent
    cumulative = torch.zeros_like(latent)
    levels = []
    for level, layer in enumerate(raw.rq.vq_layers):
        if level == 0:
            distances = layer._distances(residual)
            indices = torch.argmin(distances, dim=-1)
            selected = torch.nn.functional.embedding(indices, layer.get_code_embs())
            table = layer.get_code_embs()
        else:
            candidates = layer.cond.candidate_vectors(cumulative)
            indices = torch.cdist(residual.unsqueeze(1), candidates).squeeze(1).argmin(-1)
            selected = candidates[torch.arange(latent.shape[0], device=latent.device), indices]
            table = layer.cond.base.weight
        counts = torch.bincount(indices, minlength=layer.n_embed).double()
        prior = counts / counts.sum()
        entropy = -(prior[prior > 0] * prior[prior > 0].log()).sum()
        level_sigma2 = float(residual.var(dim=0, unbiased=False).mean())
        overlap = overlap_rate(table, prior, level_sigma2)
        levels.append({
            "level": level,
            "used_codes": int((counts > 0).sum()),
            "perplexity": float(entropy.exp()),
            "O_pi": overlap,
            "K_eff": float(1.0 / overlap),
            "sigma2": level_sigma2,
            "codebook": "base table" if level else "embedding table",
        })
        residual = residual - selected
        cumulative = cumulative + selected
    if was_training:
        raw.train()
    return {
        "levels": levels,
        "sigma2": "per-level residual variance",
        "conditional_codebook": "O_pi/K_eff computed on the base codeword table "
                                "with the selected-candidate prior",
    }
