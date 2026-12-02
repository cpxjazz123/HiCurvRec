"""Hash-bound radius-2 bridge-load target (Issue #414)."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve()
for _p in (HERE, *HERE.parents):
    if all((_p / m).is_dir() for m in ("stage2_RQ-VAE", "results", "stage1_GeneEmbedding")):
        _ROOT = _p
        break
else:
    raise FileNotFoundError("repo root not found")
TARGET = _ROOT / "results/research/issue414/bridge_load.npz"
META = _ROOT / "results/research/issue414/bridge_load.json"


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class BridgeTarget:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path is not None else TARGET
        meta = json.loads(META.read_text(encoding="utf-8"))
        if meta.get("target_sha256") != sha(self.path):
            raise ValueError("bridge target sha256 mismatch")
        with np.load(self.path, allow_pickle=False) as data:
            self.load = np.asarray(data["bridge_load"], dtype=np.float64)
            self.train_ids = np.asarray(data["train_ids"], dtype=np.int64)
        if self.load.shape != (9922,) or not np.isfinite(self.load).all() or (self.load < 0).any():
            raise ValueError("invalid bridge load vector")
        if not np.array_equal(np.sort(self.train_ids), self.train_ids):
            raise ValueError("training ids must be sorted")
        self.digest = meta["target_sha256"]
        self.meta = meta

    def weights(self, item_ids):
        ids = np.asarray(item_ids, dtype=np.int64)
        return (1.0 + self.load[ids]).astype(np.float32)
