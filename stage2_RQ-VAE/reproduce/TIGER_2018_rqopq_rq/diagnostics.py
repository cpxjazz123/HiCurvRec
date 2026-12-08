"""Per-level RQ-OPQ diagnostics for Issue #914.

sigma^2 = 1.0 * Var(Z) is measured on the encoder latent Z. OPQ codebooks live in
the two rotated 16-d subspaces; their centres are mapped back to the 32-d latent
space through R^T before O_pi is computed. R^T R = I is reported explicitly.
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
    opq = raw.rq.opq
    rotation = opq.R.detach().double()
    identity = torch.eye(rotation.shape[0], device=rotation.device, dtype=rotation.dtype)
    orth_error = float((rotation.transpose(0, 1) @ rotation - identity).abs().max())
    centres = [raw.rq.coarse.get_code_embs().double()]
    for sub in range(opq.subspaces):
        padded = torch.zeros(opq.n_embed, opq.dim, dtype=torch.float64,
                             device=rotation.device)
        padded[:, sub * opq.sub_dim:(sub + 1) * opq.sub_dim] = opq.codebooks[sub].weight.double()
        centres.append(padded @ rotation)
    levels = []
    for level, (indices, centers) in enumerate(zip(tokens.transpose(0, 1), centres)):
        counts = torch.bincount(indices, minlength=centers.shape[0]).double()
        prior = counts / counts.sum()
        entropy = -(prior[prior > 0] * prior[prior > 0].log()).sum()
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
        "orthogonality_error": orth_error,
        "O_pi": max(row["O_pi"] for row in levels),
        "K_eff": min(row["K_eff"] for row in levels),
        "collision": float(1.0 - unique / len(token_matrix)),
        "raw_unique": unique,
        "items": int(len(token_matrix)),
    }
