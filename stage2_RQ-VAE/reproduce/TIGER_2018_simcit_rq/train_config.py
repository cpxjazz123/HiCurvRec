"""Strict reader for the SimCIT train config (Issue #965).

Paths live in the trainer (framework-owned); this module only validates the
mechanism/optimisation knobs before any GPU work starts.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

FIELDS = {
    "EPOCHS": int,
    "BATCH_SIZE_PER_RANK": int,
    "LR": float,
    "WEIGHT_DECAY": float,
    "HIDDEN_SIZES": list,
    "PROJECTION_HIDDEN": list,
    "CODEBOOK_NUM": int,
    "CODEBOOK_SIZE": int,
    "CODEBOOK_DIM": int,
    "TAU": float,
    "ALPHA_INIT": float,
    "ALPHA_FINAL": float,
    "GRADIENT_CLIP_NORM": float,
    "SEED": int,
    "NUM_WORKERS": int,
    "EVAL_INTERVAL": int,
}


class ConfigError(RuntimeError):
    pass


def load_train_config(path: Path) -> SimpleNamespace:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigError("train config must be a JSON object")
    missing = sorted(set(FIELDS) - set(data))
    unknown = sorted(set(data) - set(FIELDS))
    if missing or unknown:
        raise ConfigError("config keys missing=%s unknown=%s" % (missing, unknown))
    for key, kind in FIELDS.items():
        value = data[key]
        if kind is float:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigError("%s must be numeric" % key)
            data[key] = float(value)
        elif kind is int:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ConfigError("%s must be an integer" % key)
        elif kind is list:
            if not isinstance(value, list) or not value:
                raise ConfigError("%s must be a non-empty list" % key)
            data[key] = [int(item) for item in value]
    for key in ("EPOCHS", "BATCH_SIZE_PER_RANK", "CODEBOOK_NUM", "CODEBOOK_SIZE",
                "CODEBOOK_DIM", "EVAL_INTERVAL"):
        if data[key] <= 0:
            raise ConfigError("%s must be positive" % key)
    if data["TAU"] <= 0 or data["ALPHA_INIT"] <= 0 or data["ALPHA_FINAL"] <= 0:
        raise ConfigError("tau/alpha must be positive")
    if data["ALPHA_FINAL"] > data["ALPHA_INIT"]:
        raise ConfigError("alpha_final must not exceed alpha_init")
    return SimpleNamespace(**data, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
