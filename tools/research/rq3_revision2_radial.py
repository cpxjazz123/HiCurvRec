"""Decoupled direction/radius Euclidean and hyperbolic geometry models."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from tools.research.rq3_revision_geometry import (
    ControlledViewFusion,
    curvature_distance,
)

R_MIN = 0.25
R_MAX = 2.0
NO_SELF_LOGIT = -1.0e9


class BoundedRadial(nn.Linear):
    """Linear radial coordinate squashed explicitly into [r_min, r_max]."""

    def __init__(self, in_features: int, *, r_min: float = R_MIN,
                 r_max: float = R_MAX) -> None:
        super().__init__(int(in_features), 1)
        self.r_min = float(r_min)
        self.r_max = float(r_max)
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.r_min + (self.r_max - self.r_min) * torch.sigmoid(
            super().forward(value)
        )


class RadialGeometryModel(nn.Module):
    """Shared direction+radius architecture; geometry switches only distance."""

    def __init__(
        self,
        *,
        num_items: int,
        num_views: int = 3,
        view_dim: int = 32,
        fusion_dim: int = 32,
        geometry: str = "euclidean",
        curvature: float = 1.0,
        r_min: float = R_MIN,
        r_max: float = R_MAX,
        max_norm: float = 4.0,
        radial_mode: str = "bounded",
        radial_scale: float = 0.3,
    ) -> None:
        super().__init__()
        if geometry not in ("euclidean", "hyperbolic"):
            raise ValueError("geometry must be euclidean or hyperbolic")
        if radial_mode not in ("bounded", "rms_normalized"):
            raise ValueError("radial_mode must be bounded or rms_normalized")
        self.geometry = geometry
        self.curvature = float(curvature)
        self.r_min = float(r_min)
        self.r_max = float(r_max)
        self.radial_mode = radial_mode
        self.radial_scale = float(radial_scale)
        self.fusion = ControlledViewFusion(
            num_views=num_views,
            view_dim=view_dim,
            fusion_dim=fusion_dim,
            fuse_normalize=True,
            max_norm=max_norm,
        )
        self.anchor_radial = BoundedRadial(
            fusion_dim, r_min=r_min, r_max=r_max
        )
        self.candidate_direction = nn.Embedding(int(num_items), int(fusion_dim))
        nn.init.xavier_normal_(self.candidate_direction.weight)
        self.candidate_radial = BoundedRadial(
            fusion_dim, r_min=r_min, r_max=r_max
        )

    def _radii(self, directions: torch.Tensor, head: BoundedRadial,
                valid_mask: torch.Tensor | None):
        if self.radial_mode == "bounded":
            return head(directions)
        logits = F.linear(directions, head.weight, head.bias)
        raw = torch.exp(self.radial_scale * torch.tanh(logits))
        if valid_mask is None:
            mask = torch.ones_like(raw)
        else:
            mask = valid_mask.to(dtype=raw.dtype).unsqueeze(-1)
        count = mask.sum().clamp_min(1.0)
        mean_square = (raw.square() * mask).sum() / count
        radii = raw / mean_square.sqrt().clamp_min(1e-12)
        radii = torch.clamp(radii, self.r_min, self.r_max)
        return torch.where(mask > 0, radii, torch.zeros_like(radii))

    def item_coords(self, views, valid):
        directions, has_any = self.fusion(views, valid)
        radii = self._radii(directions, self.anchor_radial, has_any)
        coords = radii * directions
        coords = torch.where(
            has_any.unsqueeze(-1), coords, torch.zeros_like(coords)
        )
        return coords, has_any

    def candidate_coords(self) -> torch.Tensor:
        directions = F.normalize(
            self.candidate_direction.weight, dim=-1, eps=1e-12
        )
        radii = self._radii(directions, self.candidate_radial, None)
        return radii * directions

    def logits(
        self,
        item_coords: torch.Tensor,
        candidate_coords: torch.Tensor,
        anchor_item_ids: torch.Tensor,
        catalog_item_ids: torch.Tensor,
        *,
        temperature: float = 1.0,
        mask_self: bool = True,
    ) -> torch.Tensor:
        query = item_coords[anchor_item_ids]
        if self.geometry == "euclidean":
            raw = -torch.cdist(query, candidate_coords, p=2)
        else:
            raw = -curvature_distance(
                query,
                candidate_coords,
                curvature=self.curvature,
            )
        logits = raw * float(temperature)
        if mask_self:
            self_mask = (
                catalog_item_ids.unsqueeze(0)
                == anchor_item_ids.unsqueeze(1)
            )
            logits = logits.masked_fill(self_mask, NO_SELF_LOGIT)
        return logits
