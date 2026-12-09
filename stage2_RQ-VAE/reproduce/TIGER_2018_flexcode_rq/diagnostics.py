"""Codebook diagnostics for the two FlexCode branches."""
from __future__ import annotations

import math

import numpy as np
import torch


@torch.no_grad()
def branch_diagnostics(branch, inputs: torch.Tensor) -> dict:
    residual = branch.encode(inputs)
    levels = []
    for level, vq in enumerate(branch.rq.vq_layers):
        centers = vq.get_code_embs()
        codes = torch.cdist(residual, centers).pow(2).argmin(dim=-1)
        counts = torch.bincount(codes, minlength=centers.shape[0]).float()
        prior = counts / counts.sum()
        used = counts > 0
        entropy = -float(torch.sum(prior[used] * torch.log(prior[used])))
        c = centers[used]
        p = prior[used]
        sigma2 = float(residual.var(dim=0, unbiased=False).mean())
        if c.shape[0] > 1:
            dist2 = torch.cdist(c, c).pow(2)
            kernel = torch.exp(-dist2 / (4.0 * max(sigma2, 1e-12)))
            overlap = float((p[:, None] * p[None, :] * kernel).sum())
        else:
            overlap = 1.0
        levels.append({
            "level": level,
            "active_codes": int(used.sum()),
            "perplexity": float(torch.exp(torch.tensor(entropy))),
            "entropy": entropy,
            "O_pi": overlap,
            "K_eff": 1.0 / max(overlap, 1e-12),
            "sigma2": sigma2,
        })
        residual = residual - centers[codes]
    return {"levels": levels}


@torch.no_grad()
def all_diagnostics(model, sem: torch.Tensor, col: torch.Tensor, pop: torch.Tensor) -> dict:
    tokens = model.get_indices(sem, col, pop).cpu().numpy().astype(np.int64)
    unique = int(len(np.unique(tokens, axis=0)))
    return {
        "semantic": branch_diagnostics(model.semantic, sem),
        "collaborative": branch_diagnostics(model.collaborative, col),
        "combined": {
            "items": int(len(tokens)),
            "raw_unique": unique,
            "collision": 1.0 - unique / len(tokens),
            "codebook_occupancy": [int(len(np.unique(tokens[:, i]))) for i in range(tokens.shape[1])],
        },
    }
