"""Norm-controlled Euclidean/hyperbolic motif fusion geometry for revised RQ3."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from tools.research.rq3_hyperbolic_geometry import (
    expmap0,
    logmap0,
    lorentz_distance_tangent_matrix,
)


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "stage2_RQ-VAE").is_dir() and (candidate / "results").is_dir():
            return candidate
    raise FileNotFoundError("repository root not found above " + str(here))


REPO = repo_root()
V3_TREE = REPO / "stage2_RQ-VAE" / "_archive" / "TIGER_2018_motifgraphsid_v3_rq"
if str(V3_TREE) not in sys.path:
    sys.path.insert(0, str(V3_TREE))
import motifgraphsid as M  # noqa: E402

DEFAULT_MAX_NORM = 4.0


def apply_norm_control(
    raw: torch.Tensor, *, fuse_normalize: bool, max_norm: float = DEFAULT_MAX_NORM
) -> torch.Tensor:
    """Apply either unit-norm projection or a smooth bounded radial norm."""
    if raw.ndim != 2:
        raise ValueError("raw fused coordinates must be 2-D")
    norm = raw.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    if fuse_normalize:
        return raw / norm
    capped = float(max_norm) * torch.tanh(norm / float(max_norm))
    return raw * (capped / norm)


def curvature_distance(
    left_tangent: torch.Tensor,
    right_tangent: torch.Tensor,
    *,
    curvature: float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Lorentz distance with negative-curvature magnitude ``curvature``."""
    return lorentz_distance_tangent_matrix(
        left_tangent, right_tangent, curvature=curvature, eps=eps
    )


class ControlledViewFusion(M.ViewFusion):
    """Same ViewFusion parameters/attention as v3 with optional radius control."""

    def __init__(
        self,
        *,
        num_views: int = len(M.MOTIF_NAMES),
        view_dim: int = M.VIEW_DIM,
        fusion_dim: int = M.FUSION_DIM,
        fuse_normalize: bool = True,
        max_norm: float = DEFAULT_MAX_NORM,
    ) -> None:
        super().__init__(
            num_views=num_views, view_dim=view_dim, fusion_dim=fusion_dim
        )
        self.fuse_normalize = bool(fuse_normalize)
        self.max_norm = float(max_norm)

    def forward(self, views: Sequence[torch.Tensor], valid: Sequence[torch.Tensor]):
        if len(views) != self.num_views or len(valid) != self.num_views:
            raise ValueError("view count mismatch")
        masks = [item.to(dtype=torch.bool) for item in valid]
        projected = []
        for projection, view, item_mask in zip(self.projections, views, masks):
            normalized = view
            if M.VIEW_NORMALIZE:
                norm = view.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                normalized = torch.where(
                    item_mask.unsqueeze(-1), view / norm, torch.zeros_like(view)
                )
            projected.append(projection(normalized))
        scores = torch.stack(
            [scorer(hidden).squeeze(-1) for scorer, hidden in zip(self.scorers, projected)],
            dim=1,
        )
        mask = torch.stack(masks, dim=1)
        masked_scores = scores.masked_fill(~mask, M.NO_VIEW_LOGIT)
        attention = torch.softmax(masked_scores, dim=1) * mask.to(scores.dtype)
        denominator = attention.sum(dim=1, keepdim=True).clamp_min(1e-12)
        has_any = mask.any(dim=1)
        attention = torch.where(
            has_any.unsqueeze(-1), attention / denominator, torch.zeros_like(attention)
        )
        raw = (attention.unsqueeze(-1) * torch.stack(projected, dim=1)).sum(dim=1)
        controlled = apply_norm_control(
            raw, fuse_normalize=self.fuse_normalize, max_norm=self.max_norm
        )
        fused = torch.where(has_any.unsqueeze(-1), controlled, torch.zeros_like(controlled))
        return fused, has_any
