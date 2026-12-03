"""Issue #532: heavy-tail-robust curvature calibration and spectral bands.

Three pieces, all on top of the frozen #488 backbone:

1. ``phi`` — per-band heavy-tail-robust tangent compression
   ``phi_k(x) = asinh(|x|/sigma_k) / (|x|/sigma_k) * x/sigma_k`` with the
   second-order Taylor branch at the origin.  It is direction preserving, has
   first-order slope 1 in the dimensionless variable, and maps extreme motif
   radii into the stable working band of the geodesic formulas.
2. ``edge_curvature_loss`` — the motif-edge geometric calibration of the four
   signed curvatures.  It only touches the frozen target coordinates and
   ``alpha`` (plus a weak quadratic prior), so it cannot be gamed by collapsing
   the codebooks.
3. ``alignment_loss`` — spectral-band decoupling: block 0 (dims 0..7) is aligned
   by the full and prefix codes with weights 0.75/0.25, blocks 1..3 only by the
   full code.  The total block weight is exactly 1 per band.

The geodesic distance and diameter normalisation are the verified #528 module.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from geoalign import C_MAX, PARTS, SUB_DIM, geodesic_distance

EDGE_SAMPLES = 4096
SEED = 42
MU_ALPHA = 1e-3
CURV_WEIGHT = 0.05
PREFIX_BLOCK0_WEIGHT = 0.25
HUBER_DELTA = 1.0


def band_scale(coords: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """RMS scale of each 8-dim band over the valid motif nodes."""
    coords = np.asarray(coords, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    part = coords[valid].reshape(-1, PARTS, SUB_DIM)
    sigma = np.sqrt(np.mean(np.sum(part * part, axis=-1), axis=0))
    if np.any(sigma <= 0) or not np.isfinite(sigma).all():
        raise ValueError("degenerate band scale")
    return sigma.astype(np.float64)


def phi(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Per-band asinh compression; identity-slope at the origin."""
    shape = x.shape
    if shape[-1] != PARTS * SUB_DIM:
        raise ValueError("expected 32-dimensional band coordinates")
    part = x.reshape(*shape[:-1], PARTS, SUB_DIM)
    sigma = sigma.to(device=x.device, dtype=x.dtype)
    radius = part.norm(dim=-1)
    scaled = radius / sigma
    tiny = scaled < 1e-6
    safe = scaled.clamp_min(1e-20)
    ratio = torch.where(tiny, 1.0 - scaled * scaled / 6.0,
                        torch.asinh(safe) / safe)
    return (part * (ratio / sigma).unsqueeze(-1)).reshape(*shape)


def sample_motif_edges(coords: np.ndarray, valid: np.ndarray,
                       *, samples: int = EDGE_SAMPLES, seed: int = SEED,
                       repo_root: str | Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically sample positive triangle-adjacency edges (weighted).

    ``repo_root`` is passed by the trainer because the staged source tree cannot
    rely on ``graphcoord.repo_root`` from inside the immutable run snapshot.
    """
    from graphcoord import load_adjacency
    from graphm3 import triangle_adjacency

    path = None
    if repo_root is not None:
        path = Path(repo_root) / "assets" / "behavior_graph_2018" / "undirected.npz"
    tri = triangle_adjacency(load_adjacency(path)).tocoo()
    valid = np.asarray(valid, dtype=bool)
    upper = tri.row < tri.col
    keep = upper & valid[tri.row] & valid[tri.col] & (tri.data > 0)
    rows = tri.row[keep].astype(np.int64)
    cols = tri.col[keep].astype(np.int64)
    weights = tri.data[keep].astype(np.float64)
    if rows.size == 0:
        raise ValueError("no valid motif edges to sample")
    probability = weights / weights.sum()
    rng = np.random.default_rng(seed)
    index = rng.choice(rows.size, size=int(samples), replace=True, p=probability)
    return rows[index], cols[index]


class CurvSpecHead(nn.Module):
    """Linear readout + four signed curvatures + robust phi reference bank."""

    def __init__(self, coords: np.ndarray, valid: np.ndarray,
                 edges: tuple[np.ndarray, np.ndarray] | None = None, *,
                 seed: int = SEED, pairs: int = EDGE_SAMPLES,
                 repo_root: str | Path | None = None):
        super().__init__()
        coords = np.asarray(coords, dtype=np.float64)
        valid = np.asarray(valid, dtype=bool)
        if coords.shape[1] != PARTS * SUB_DIM or not valid.any():
            raise ValueError("target shape/mask mismatch")
        from graphcoord import build_readout

        self.head = build_readout(PARTS * SUB_DIM, PARTS * SUB_DIM)
        self.alpha = nn.Parameter(torch.zeros(PARTS))
        sigma = band_scale(coords, valid)
        self.register_buffer("sigma", torch.from_numpy(sigma.astype(np.float32)))
        phi_all = np.zeros_like(coords, dtype=np.float64)
        with torch.no_grad():
            phi_all[valid] = phi(torch.from_numpy(coords[valid]).float(),
                                 torch.from_numpy(sigma.astype(np.float32))).double().numpy()
        if np.any(phi_all[~valid] != 0.0):
            raise ValueError("invalid rows must stay zero")
        self.register_buffer("phi_all", torch.from_numpy(phi_all.astype(np.float32)))
        rng = np.random.default_rng(seed)
        selected = coords[valid]
        idx = rng.integers(0, selected.shape[0], size=(int(pairs), 2), dtype=np.int64)
        ref = phi_all[valid][idx].reshape(int(pairs), 2, PARTS * SUB_DIM)
        self.register_buffer("ref_u", torch.from_numpy(ref[:, 0].reshape(-1, PARTS * SUB_DIM).astype(np.float32)))
        self.register_buffer("ref_v", torch.from_numpy(ref[:, 1].reshape(-1, PARTS * SUB_DIM).astype(np.float32)))
        with torch.no_grad():
            zero = torch.zeros(PARTS, dtype=torch.float64)
            ref0 = geodesic_distance(self.ref_u, self.ref_v, zero).double()
        ref_d0 = ref0.pow(2).mean(dim=0).sqrt()
        if torch.any(ref_d0 <= 0):
            raise ValueError("degenerate reference diameter")
        self.register_buffer("ref_d0", ref_d0.to(torch.float32))
        if edges is None:
            edges = sample_motif_edges(coords, valid, samples=int(pairs), seed=seed,
                                       repo_root=repo_root)
        edge_u, edge_v = edges
        self.register_buffer("edge_u", torch.from_numpy(np.asarray(edge_u, dtype=np.int64)))
        self.register_buffer("edge_v", torch.from_numpy(np.asarray(edge_v, dtype=np.int64)))

    def curvatures(self) -> torch.Tensor:
        return C_MAX * torch.tanh(self.alpha)

    def diameter_ratio(self) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.curvatures().to(torch.float64)
        d = geodesic_distance(self.ref_u, self.ref_v, c.to(torch.float32)).to(torch.float64)
        dc = d.pow(2).mean(dim=0).sqrt()
        ratio = (self.ref_d0.to(torch.float64) / dc).clamp_min(1e-6)
        return ratio, ratio * dc

    def normalized_distance(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        c = self.curvatures()
        ratio, _ = self.diameter_ratio()
        return geodesic_distance(u, v, c) * ratio.to(u.dtype)

    def band_losses(self, codes: torch.Tensor, target_phi: torch.Tensor,
                    valid: torch.Tensor) -> torch.Tensor:
        """Project codes through ``self.head`` then score each band."""
        valid = valid.to(torch.bool)
        if not bool(valid.any()):
            return codes[:0].new_zeros((0, PARTS))
        prediction = self.head(codes)
        sigma = self.sigma.to(device=prediction.device, dtype=prediction.dtype)
        pred_phi = phi(prediction[valid], sigma)
        distance = self.normalized_distance(pred_phi, target_phi[valid])
        per_band = distance * (sigma / float(SUB_DIM) ** 0.5).reshape(1, PARTS)
        absolute = per_band.abs()
        return torch.where(absolute <= HUBER_DELTA,
                           0.5 * per_band * per_band,
                           absolute - 0.5 * HUBER_DELTA)

    def alignment_loss(self, full: torch.Tensor, prefix: torch.Tensor,
                       target_phi: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        full_terms = self.band_losses(full, target_phi, valid)
        prefix_terms = self.band_losses(prefix, target_phi, valid)
        if full_terms.numel() == 0:
            return full.sum() * 0.0
        block0 = (0.75 * full_terms[:, 0]
                  + PREFIX_BLOCK0_WEIGHT * prefix_terms[:, 0]).mean()
        high = full_terms[:, 1:].mean(dim=0).sum()
        return 0.25 * (block0 + high)

    def edge_curvature_loss(self, mu: float = MU_ALPHA) -> torch.Tensor:
        c = self.curvatures()
        d = self.normalized_distance(self.phi_all[self.edge_u], self.phi_all[self.edge_v])
        d = d.to(torch.float64)
        curvature = 0.25 * d.pow(2).mean(dim=0).sum()
        prior = 0.5 * float(mu) * self.alpha.to(torch.float64).pow(2).sum()
        return (curvature + prior).to(torch.float32)

    def edge_geodesic_sq(self) -> dict[str, torch.Tensor]:
        """Edge length^2 at c=0 and at the learned curvature, plus their ratio."""
        u = self.phi_all[self.edge_u]
        v = self.phi_all[self.edge_v]
        zero = torch.zeros(PARTS, device=u.device)
        euc = geodesic_distance(u, v, zero).to(torch.float64).pow(2).mean(dim=0)
        curv = self.normalized_distance(u, v).to(torch.float64).pow(2).mean(dim=0)
        return {"euc": euc, "curv": curv, "ratio": curv / euc.clamp_min(1e-12)}


__all__ = ["CurvSpecHead", "band_scale", "phi", "sample_motif_edges",
           "PREFIX_BLOCK0_WEIGHT", "CURV_WEIGHT", "MU_ALPHA"]
