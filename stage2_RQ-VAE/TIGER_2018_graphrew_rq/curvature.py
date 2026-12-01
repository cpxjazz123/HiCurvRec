"""Hash-bound per-item truncated Ollivier-Ricci signatures (Issue #397)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

TARGET_REL = ("results", "research", "issue397", "curvature_targets.npz")
META_REL = ("results", "research", "issue397", "curvature_targets.json")
GRAPHCOORD_SHA256 = "a386926afbe315bf0e41703652218f11011409134f87e124dd69b4e5db9971ef"


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if all((candidate / marker).is_dir() for marker in ("stage2_RQ-VAE", "results", "stage1_GeneEmbedding")):
            return candidate
    raise FileNotFoundError("repository root not found above " + str(here))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class CurvatureTarget:
    REQUIRED = {"raw", "features", "degree", "bucket", "valid"}

    def __init__(self, path: Path | str | None = None):
        root = repo_root()
        self.path = Path(path) if path is not None else root.joinpath(*TARGET_REL)
        self.meta_path = root.joinpath(*META_REL)
        if not self.path.is_file() or not self.meta_path.is_file():
            raise FileNotFoundError("missing curvature target or metadata")
        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        actual = sha256(self.path)
        if meta.get("target_sha256") != actual:
            raise ValueError("curvature target sha256 disagrees with metadata")
        if meta.get("graphcoord_target_sha256") != GRAPHCOORD_SHA256:
            raise ValueError("curvature target is bound to another GraphCoord target")
        with np.load(self.path, allow_pickle=False) as data:
            missing = self.REQUIRED.difference(data.files)
            if missing:
                raise ValueError("curvature target lacks " + ", ".join(sorted(missing)))
            self.raw = np.asarray(data["raw"], dtype=np.float32)
            self.features = np.asarray(data["features"], dtype=np.float32)
            self.degree = np.asarray(data["degree"], dtype=np.int64)
            self.bucket = np.asarray(data["bucket"], dtype=np.int64)
            self.valid = np.asarray(data["valid"], dtype=bool)
        if self.features.ndim != 2 or self.features.shape[1] != 2:
            raise ValueError("curvature feature shape mismatch")
        if self.valid.shape != (self.features.shape[0],):
            raise ValueError("curvature mask shape mismatch")
        if not np.isfinite(self.features).all() or not np.isfinite(self.raw).all():
            raise ValueError("curvature target contains non-finite values")
        if np.any(self.features[~self.valid] != 0):
            raise ValueError("isolated rows must carry zero curvature features")
        self.digest = actual
        self.meta = meta

    @property
    def coverage(self) -> float:
        return float(self.valid.mean())

    def tensors(self, device: torch.device):
        return (torch.from_numpy(self.features).to(device),
                torch.from_numpy(self.valid).to(device))


WEIGHT_SCALE = 0.2


def normalized_row_weights(target: "CurvatureTarget", coordinate_valid: np.ndarray):
    """Issue #402: ``1 - 0.2 tanh(c_i)`` normalised by the valid global mean."""
    coordinate_valid = np.asarray(coordinate_valid, dtype=bool)
    curvature = target.features[:, 0].astype(np.float64)
    raw = 1.0 - WEIGHT_SCALE * np.tanh(curvature)
    common = target.valid & coordinate_valid
    if not bool(common.any()):
        raise ValueError("no item is valid in both curvature and coordinate targets")
    scale = float(raw[common].mean())
    weights = np.ones(curvature.shape, dtype=np.float64)
    weights[common] = raw[common] / scale
    missing = int((coordinate_valid & ~target.valid).sum())
    return weights, {
        "weight_scale": WEIGHT_SCALE,
        "normalizer": scale,
        "valid_common": int(common.sum()),
        "missing_curvature": missing,
        "min": float(weights[common].min()),
        "max": float(weights[common].max()),
        "mean": float(weights[common].mean()),
    }
