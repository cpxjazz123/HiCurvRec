"""Curvature features for the latent bias (fixed file, hash-checked)."""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
import torch

def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if all((candidate / marker).is_dir() for marker in ("stage2_RQ-VAE", "results", "stage1_GeneEmbedding")):
            return candidate
    raise FileNotFoundError("repository root not found above " + str(here))


TARGET = _repo_root() / "results/research/issue397/curvature_targets.npz"


def load_features() -> torch.Tensor:
    if not TARGET.is_file():
        raise FileNotFoundError("missing curvature features: " + str(TARGET))
    with np.load(TARGET, allow_pickle=False) as data:
        features = np.asarray(data["features"], dtype=np.float32)
    if features.shape != (9922, 2) or not np.isfinite(features).all():
        raise ValueError("invalid curvature feature table")
    return torch.from_numpy(features)
