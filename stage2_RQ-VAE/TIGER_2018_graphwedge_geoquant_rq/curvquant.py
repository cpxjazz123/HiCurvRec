"""Issue #564: calibrated product constant-curvature residual quantization.

The four 8-d block curvatures are frozen at the deterministic #550 curvdiff
calibration and annealed from exact zero over 100 epochs.  The quantizer never
receives a gradient into curvature; at scale zero every operation reduces
exactly to the frozen #501 Euclidean quantizer.
"""
from __future__ import annotations

import torch

from curvdiff import BLOCK_DIM, BLOCKS, RANK, block_rms, exp_map, log_norm, mobius_add

CMAX = 0.8
WARMUP_EPOCHS = 100
# Copied from the deterministic #550 curvdiff calibration on the same wedge
# target; these values are frozen and never optimized by Stage2.
CALIBRATED_CURVATURES = (-0.31871453, 0.62221783, 0.66094804, 0.64508620)


def curvatures(alpha: torch.Tensor) -> torch.Tensor:
    return CMAX * torch.tanh(alpha)


def effective_curvatures(epoch: int, device=None) -> torch.Tensor:
    """Zero-curvature start -> calibrated c* over the first 100 epochs."""
    factor = min(1.0, max(0.0, float(epoch)) / WARMUP_EPOCHS)
    return factor * torch.tensor(CALIBRATED_CURVATURES, dtype=torch.float32,
                                 device=device)


def curvature_scale(epoch: int) -> float:
    return min(1.0, max(0.0, float(epoch)) / WARMUP_EPOCHS)


def _check_scales(scales: torch.Tensor) -> None:
    if not torch.isfinite(scales).all() or bool((scales <= 0).any()):
        raise ValueError("block scales must be finite and positive")


def curvature_distance(latent: torch.Tensor, code_embs: torch.Tensor,
                       alpha: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Pairwise product-geodesic distance ``[B, K]``.

    ``latent`` and ``code_embs`` are in the original 32-d tangent coordinates;
    every block is normalized by its current RMS scale before the exact
    constant-curvature distance and rescaled afterwards.  At ``alpha = 0`` this
    is exactly the Euclidean distance.
    """
    if latent.ndim != 2 or latent.shape[1] != RANK:
        raise ValueError("latent must be [rows, 32]")
    if code_embs.ndim != 2 or code_embs.shape[1] != RANK:
        raise ValueError("code embeddings must be [codes, 32]")
    _check_scales(scales)
    c = curvatures(alpha)
    parts = []
    for block in range(BLOCKS):
        sl = slice(block * BLOCK_DIM, (block + 1) * BLOCK_DIM)
        scale = scales[block]
        r = latent[:, None, sl] / scale
        e = code_embs[None, :, sl] / scale
        pr = exp_map(r, c[block])
        pe = exp_map(e, c[block])
        w = mobius_add(-pr, pe, c[block])
        distance = log_norm(w, c[block]) * scale
        parts.append(distance * distance)
    return torch.sqrt(torch.stack(parts, dim=0).sum(dim=0) + 1e-12)


def curvature_point_distance(residual: torch.Tensor, code: torch.Tensor,
                             alpha: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Elementwise product-geodesic distance for aligned ``[rows, 32]`` points."""
    if residual.shape != code.shape or residual.ndim != 2 or residual.shape[1] != RANK:
        raise ValueError("residual and code must both be [rows, 32]")
    _check_scales(scales)
    c = curvatures(alpha)
    parts = []
    for block in range(BLOCKS):
        sl = slice(block * BLOCK_DIM, (block + 1) * BLOCK_DIM)
        scale = scales[block]
        pr = exp_map(residual[:, sl] / scale, c[block])
        pe = exp_map(code[:, sl] / scale, c[block])
        w = mobius_add(-pr, pe, c[block])
        distance = log_norm(w, c[block]) * scale
        parts.append(distance * distance)
    return torch.sqrt(torch.stack(parts, dim=0).sum(dim=0) + 1e-12)


def _log_map(w: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    norm = torch.linalg.vector_norm(w, dim=-1, keepdim=True)
    direction = w / norm.clamp_min(1e-12)
    return log_norm(w, c).unsqueeze(-1) * direction


def geodesic_residual(residual: torch.Tensor, code: torch.Tensor,
                      alpha: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Möbius residual ``s * log((-exp(e/s)) ⊕ exp(r/s))`` by block."""
    if residual.shape != code.shape or residual.ndim != 2 or residual.shape[1] != RANK:
        raise ValueError("residual and code must both be [rows, 32]")
    _check_scales(scales)
    c = curvatures(alpha)
    output = []
    for block in range(BLOCKS):
        sl = slice(block * BLOCK_DIM, (block + 1) * BLOCK_DIM)
        scale = scales[block]
        pr = exp_map(residual[:, sl] / scale, c[block])
        pe = exp_map(code[:, sl] / scale, c[block])
        w = mobius_add(-pe, pr, c[block])
        output.append(_log_map(w, c[block]) * scale)
    return torch.cat(output, dim=1)


def geodesic_quant_loss(residual: torch.Tensor, selected_code: torch.Tensor,
                        alpha: torch.Tensor, scales: torch.Tensor, *, beta: float) -> torch.Tensor:
    """Same-manifold commitment/codebook loss for the selected code."""
    detached_residual = residual.detach()
    detached_code = selected_code.detach()
    a = curvature_point_distance(detached_residual, selected_code, alpha, scales)
    b = curvature_point_distance(residual, detached_code, alpha, scales)
    # Match F.mse_loss's mean over all 32 coordinates at zero curvature.
    return (a * a).mean() / RANK + float(beta) * (b * b).mean() / RANK
