"""Strict config reader for LAMIA (Issue #982)."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
from types import SimpleNamespace
FIELDS = {"EPOCHS": int, "BATCH_SIZE_PER_RANK": int, "LR": float, "WEIGHT_DECAY": float,
          "PALETTE_HEADS": int, "PALETTE_DIM": int, "KMEANS_K": int,
          "CONTRASTIVE_WEIGHT": float, "LAMBDA_CODE": float, "SOFT_TEMPERATURE": float, "GRADIENT_CLIP_NORM": float,
          "SEED": int, "ORTHOGONAL_SEED": int, "NUM_WORKERS": int, "EVAL_INTERVAL": int}
class ConfigError(RuntimeError):
    pass
def load_train_config(path: Path) -> SimpleNamespace:
    path = Path(path); data = json.loads(path.read_text(encoding="utf-8"))
    missing = sorted(set(FIELDS) - set(data)); unknown = sorted(set(data) - set(FIELDS))
    if missing or unknown:
        raise ConfigError("config keys missing=%s unknown=%s" % (missing, unknown))
    for key, kind in FIELDS.items():
        value = data[key]
        if kind is int and (isinstance(value, bool) or not isinstance(value, int)):
            raise ConfigError("%s must be an integer" % key)
        if kind is float:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigError("%s must be numeric" % key)
            data[key] = float(value)
    if data["PALETTE_HEADS"] < 2 or data["KMEANS_K"] < 2:
        raise ConfigError("PALETTE_HEADS/KMEANS_K must be >= 2")
    return SimpleNamespace(**data, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
