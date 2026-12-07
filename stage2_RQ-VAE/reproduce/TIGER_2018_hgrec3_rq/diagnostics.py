"""Per-level HG-Rec codebook diagnostics for Issue #854.

The v2 skill records, at short-run eval epochs, the active codes, perplexity
and the paper's Eq. (1) ``O_pi`` / ``K_eff`` with ``sigma2 = Var(Z)``.  HG-Rec
defines the quantiser in the Poincare ball, so the codeword overlap is measured
with the squared ball distance of the paper's Eq. (4)-(5), not the Euclidean
one.  Selection and the tangent-space residual update mirror hyper_rq.
"""
from __future__ import annotations

import torch

import hyper_rq


def overlap_rate(codebook_ball: torch.Tensor, prior: torch.Tensor, sigma2: float) -> float:
    centers = codebook_ball.detach().double()
    prior = prior.detach().double()
    n = centers.shape[0]
    total = 0.0
    for start in range(0, n, 64):
        block = centers[start:start + 64]
        squared = hyper_rq._squared_poincare(
            centers[:, None, :], block[None, :, :]).squeeze(-1)
        kernel = torch.exp(-squared / (4.0 * float(sigma2)))
        total += float((prior[:, None] * prior[start:start + 64][None, :] * kernel).sum())
    return total


@torch.no_grad()
def codebook_diagnostics(model, embeddings: torch.Tensor) -> dict:
    """Occupancy, perplexity and O_pi / K_eff over the real ball selection path."""
    raw = model.module if hasattr(model, "module") else model
    was_training = raw.training
    raw.eval()
    device = next(raw.parameters()).device
    embeddings = embeddings.to(device)
    residual = raw.encoder(embeddings)
    levels = []
    for level, layer in enumerate(raw.rq.vq_layers):
        distances = layer._distances(residual)
        indices = layer._indices(distances, infer_use_sk=False)
        code_ball = hyper_rq._ball(layer.get_code_embs(), radial_scale=layer.radial_scale)
        counts = torch.bincount(indices, minlength=layer.n_embed).double()
        prior = counts / counts.sum()
        entropy = -(prior[prior > 0] * prior[prior > 0].log()).sum()
        level_sigma2 = float(residual.var(dim=0, unbiased=False).mean())
        overlap = overlap_rate(code_ball, prior, level_sigma2)
        levels.append({
            "level": level,
            "used_codes": int((counts > 0).sum()),
            "perplexity": float(entropy.exp()),
            "O_pi": overlap,
            "K_eff": float(1.0 / overlap),
            "sigma2": level_sigma2,
            "radius": float(code_ball.norm(dim=-1).max()),
        })
        picked = hyper_rq._log0(code_ball)[indices]
        residual = residual - picked
    if was_training:
        raw.train()
    return {"levels": levels, "sigma2": "per-level tangent residual variance",
            "metric": "squared Poincare distance (paper Eq. 4-5)"}
