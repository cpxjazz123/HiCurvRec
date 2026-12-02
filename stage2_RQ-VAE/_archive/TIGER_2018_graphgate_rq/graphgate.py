"""Issue #490: 1-hop fragmentation role as a sample-level gate on the
graph-coordinate distillation loss.

The gate reuses the frozen #482 fragmentation target (exact-degree z-score of
``1 - max_component/d``), turns it into a static per-item weight

    g~(v) = sigmoid(-alpha * y_frag(v)),   alpha = 0.5
    g(v)  = clip(g~(v) / mean_{valid} g~, 0.25, 2.0),

and replaces the unweighted Huber mean with the g-weighted mean.  At
``alpha = 0`` the weights are exactly one and the loss is the baseline's.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import graphcoord as GC

ALPHA = 0.5
CLIP_LOW = 0.25
CLIP_HIGH = 2.0
HUBER_DELTA = 1.0
FRAG_REL = ("results", "research", "issue482", "egofrag_target.npz")
FRAG_SHA256 = "0c83fcce47f54145199a96260dfdca7b7b7407a63e94e4cae41fe55e363150c8"
GATE_REL = ("results", "research", "issue490", "gate_weights.npz")
GATE_SCHEMA = "genrec.issue490.gate_weights/1"
GATE_SHA256 = "bac8b8debb5530a9e848dac7193d2219ee1fc11611dc57afb59667e1ef1146cd"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def gating_weights(y, valid, degree, *, alpha: float = ALPHA,
                   clip_low: float = CLIP_LOW, clip_high: float = CLIP_HIGH):
    """Return ``(g, raw)`` with the mean over ``valid`` exactly one.

    ``valid`` is the fragmentation mask (degree >= 2).  Nodes outside it carry
    the neutral weight ``1.0`` (the coordinate target masks the isolated ones).
    """
    y = np.asarray(y, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    degree = np.asarray(degree, dtype=np.int64)
    if y.shape != valid.shape or y.shape != degree.shape:
        raise ValueError("gate arrays disagree")
    if not bool(valid.any()):
        raise ValueError("no valid node for the gate")
    raw = 1.0 / (1.0 + np.exp(alpha * y))
    scale = float(raw[valid].mean())
    if scale <= 0.0:
        raise ValueError("degenerate gate normaliser")
    g = np.clip(raw / scale, clip_low, clip_high)
    g[~valid] = 1.0
    mean = float(g[valid].mean())
    if abs(mean - 1.0) > 1e-9:
        # The clip must not bite on this graph; if it does the frozen contract is
        # violated rather than silently renormalised.
        raise ValueError("clip moved the valid-mean gate away from one: %.12f" % mean)
    return g.astype(np.float64), raw.astype(np.float64)


def build_gate(frag_path: Path | str | None = None, *, alpha: float = ALPHA) -> dict:
    root = GC.repo_root()
    path = Path(frag_path) if frag_path is not None else root.joinpath(*FRAG_REL)
    if _sha256(path) != FRAG_SHA256:
        raise ValueError("fragmentation target sha256 mismatch for issue #490")
    with np.load(path, allow_pickle=False) as data:
        y = np.asarray(data["y"], dtype=np.float64)
        valid = np.asarray(data["valid"], dtype=bool)
        degree = np.asarray(data["degree"], dtype=np.int64)
        item_ids = np.asarray(data["item_ids"], dtype=np.int64)
    g, raw = gating_weights(y, valid, degree, alpha=alpha)
    return {"g": g, "raw": raw, "y": y, "valid": valid, "degree": degree,
            "item_ids": item_ids}


class GraphGate:
    """Hash-bound static gate loaded by the trainer."""

    REQUIRED = {"g", "raw", "y", "valid", "degree", "item_ids", "content_digest",
                "frag_sha256", "alpha", "clip_low", "clip_high", "schema"}

    def __init__(self, path: Path | str):
        self.path = Path(path)
        with np.load(self.path, allow_pickle=False) as data:
            missing = self.REQUIRED.difference(data.files)
            if missing:
                raise ValueError("gate lacks " + ", ".join(sorted(missing)))
            self.g = np.asarray(data["g"], dtype=np.float32)
            self.raw = np.asarray(data["raw"], dtype=np.float32)
            self.y = np.asarray(data["y"], dtype=np.float32)
            self.valid = np.asarray(data["valid"], dtype=bool)
            self.degree = np.asarray(data["degree"], dtype=np.int64)
            self.item_ids = np.asarray(data["item_ids"], dtype=np.int64)
            self.digest = str(data["content_digest"].item())
            self.frag_sha256 = str(data["frag_sha256"].item())
            self.alpha = float(data["alpha"].item())
            self.clip_low = float(data["clip_low"].item())
            self.clip_high = float(data["clip_high"].item())
            self.schema = str(data["schema"].item())
        if self.schema != GATE_SCHEMA:
            raise ValueError("gate schema mismatch")
        if self.frag_sha256 != FRAG_SHA256:
            raise ValueError("gate does not bind the frozen fragmentation target")
        if self.item_ids.shape != self.g.shape or self.valid.shape != self.g.shape:
            raise ValueError("gate arrays disagree")
        if np.any(self.g[~self.valid] != 1.0):
            raise ValueError("invalid rows must carry the neutral weight")
        if abs(float(self.g[self.valid].mean()) - 1.0) > 1e-6:
            raise ValueError("valid-mean gate is not one")
        if np.any(self.g < self.clip_low - 1e-9) or np.any(self.g > self.clip_high + 1e-9):
            raise ValueError("gate outside its clip bounds")

    def tensors(self, device):
        return torch.from_numpy(self.g).to(device)


def weighted_coordinate_loss(head: nn.Module, quantized: torch.Tensor,
                             target: torch.Tensor, valid: torch.Tensor,
                             weights: torch.Tensor, *, weight: float = 1.0,
                             delta: float = HUBER_DELTA) -> torch.Tensor:
    """g-weighted Huber mean over valid rows and components, times ``weight``."""
    if float(weight) == 0.0:
        return quantized.sum() * 0.0
    prediction = head(quantized)
    valid = valid.to(dtype=torch.bool)
    if not bool(valid.any()):
        return prediction.sum() * 0.0
    diff = prediction[valid] - target[valid]
    absolute = diff.abs()
    huber = torch.where(absolute <= delta, 0.5 * diff * diff, absolute - 0.5 * delta)
    sample = huber.mean(dim=-1)
    sample_weights = weights[valid].to(dtype=sample.dtype)
    return float(weight) * (sample * sample_weights).sum() / sample_weights.sum()
