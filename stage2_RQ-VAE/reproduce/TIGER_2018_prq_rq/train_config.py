"""Strict config reader for the post-hoc PRQ-KMeans tokenizer."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
from types import SimpleNamespace

FIELDS = {
    "EPOCHS": int, "CODEBOOK_NUM": int, "CODEBOOK_SIZE": list, "CODEBOOK_DIM": int,
    "TOPK": int, "BETA": float, "ITERATIONS": int, "SEED": int,
    "EVAL_INTERVAL": int,
}

class ConfigError(RuntimeError):
    pass

def load_train_config(path: Path) -> SimpleNamespace:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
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
        if kind is list:
            if not isinstance(value, list) or not value:
                raise ConfigError("%s must be a non-empty list" % key)
            data[key] = [int(item) for item in value]
    if data["TOPK"] < 1 or data["ITERATIONS"] < 1:
        raise ConfigError("TOPK/ITERATIONS must be positive")
    return SimpleNamespace(**data, path=str(path),
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest())
