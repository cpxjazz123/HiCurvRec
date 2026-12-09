"""Strict config reader for FlexCode (Issue #980)."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
from types import SimpleNamespace

FIELDS = {
    "EPOCHS": int, "BATCH_SIZE_PER_RANK": int, "LR": float, "WEIGHT_DECAY": float,
    "HIDDEN_SIZES": list, "DROPOUT": float,
    "CODEBOOK_NUM": int, "CODEBOOK_SIZE": list, "CODEBOOK_DIM": int,
    "BETA": float, "VQ_TYPE": str, "EMA_DECAY": float, "SK_EPSILON": float, "SK_ITERS": int,
    "TOTAL_TOKENS": int, "TAU": float, "TAU_M": float,
    "LAMBDA_CCA": float, "LAMBDA_LB": float, "LAMBDA_SMOOTH": float,
    "GATE_INIT_W": float, "GATE_INIT_B": float,
    "GRADIENT_CLIP_NORM": float, "SEED": int, "NUM_WORKERS": int, "EVAL_INTERVAL": int,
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
    if data["TOTAL_TOKENS"] != data["CODEBOOK_NUM"]:
        raise ConfigError("TOTAL_TOKENS must equal CODEBOOK_NUM")
    if data["TAU"] <= 0 or data["TAU_M"] <= 0:
        raise ConfigError("TAU/TAU_M must be positive")
    return SimpleNamespace(**data, path=str(path),
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest())
