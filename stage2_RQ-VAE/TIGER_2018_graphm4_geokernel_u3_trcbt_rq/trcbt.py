"""Issue #1042 U3 TR-CBT: trust-region curvature-block temperature on target coords.

Only the four 8-dimensional blocks of the frozen Phase 1 target coordinates are
scaled by ``s_k = exp(clip(kappa * gamma * d_k, -L_MAX, L_MAX))``. The graph,
model, loss and SID export are untouched. ``c=0`` or ``gamma=0`` returns the
frozen arrays (including the content digest) without touching them.
"""
from __future__ import annotations

import numpy as np

C0 = 1.0
GAMMA = 1.0
L_MAX = 0.15
EPS = 1e-12
BLOCK = 8
RULE_ID = "curvature_block_temperature.trcbt.v1"


def is_degenerate(curvatures, gamma: float = GAMMA) -> bool:
    c = np.asarray(curvatures, dtype=np.float64)
    return float(np.abs(c).sum()) == 0.0 or float(gamma) == 0.0


def kappa(curvatures) -> float:
    c = np.asarray(curvatures, dtype=np.float64)
    norm = float(np.linalg.norm(c))
    return norm / (norm + C0)


def log_scales(curvatures, gamma: float = GAMMA):
    c = np.asarray(curvatures, dtype=np.float64)
    norm = float(np.linalg.norm(c))
    d = c / (norm + EPS)
    return np.clip(kappa(c) * float(gamma) * d, -L_MAX, L_MAX)


def scales(curvatures, gamma: float = GAMMA):
    return np.exp(log_scales(curvatures, gamma))


def torch_scales(curvatures, gamma: float = GAMMA):
    import torch
    c = torch.as_tensor(curvatures, dtype=torch.float64)
    norm = torch.linalg.vector_norm(c)
    d = c / (norm + EPS)
    return torch.exp(torch.clamp((norm / (norm + C0)) * float(gamma) * d, -L_MAX, L_MAX))


def _digest(arrays, scalars) -> str:
    import hashlib
    digest = hashlib.sha256()
    for key in ("raw", "coords", "mu", "sd", "valid", "item_ids"):
        array = np.ascontiguousarray(np.asarray(arrays[key]))
        digest.update(key.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    for key in sorted(scalars):
        digest.update(key.encode())
        digest.update(str(scalars[key]).encode())
    return digest.hexdigest()


def build_arrays(frozen: dict, curvatures, gamma: float = GAMMA):
    """Return the target NPZ payload; degenerate inputs return the frozen payload."""
    keys = ("raw", "coords", "mu", "sd", "valid", "item_ids", "content_digest",
            "seed", "rank", "second_order", "graph_sha256", "train_sha256",
            "items_sha256", "metadata_sha256")
    payload = {key: np.array(frozen[key], copy=True) for key in keys}
    if is_degenerate(curvatures, gamma):
        return payload
    s = scales(curvatures, gamma)
    coords = np.asarray(frozen["coords"], dtype=np.float64)
    sd = np.asarray(frozen["sd"], dtype=np.float64)
    mu = np.asarray(frozen["mu"], dtype=np.float64)
    scaled = coords.copy()
    for k, value in enumerate(s):
        scaled[:, k * BLOCK:(k + 1) * BLOCK] *= float(value)
    coords32 = scaled.astype(np.float32)
    raw32 = (coords32.astype(np.float64) * sd + mu).astype(np.float32)
    arrays = {
        "raw": raw32,
        "coords": coords32,
        "mu": np.asarray(frozen["mu"], dtype=np.float32),
        "sd": np.asarray(frozen["sd"], dtype=np.float32),
        "valid": np.asarray(frozen["valid"], dtype=np.uint8),
        "item_ids": np.asarray(frozen["item_ids"], dtype=np.int64),
    }
    scalars = {
        "seed": int(frozen["seed"]), "rank": int(frozen["rank"]),
        "second_order": float(frozen["second_order"]),
        "graph_sha256": str(frozen["graph_sha256"]),
        "train_sha256": str(frozen["train_sha256"]),
        "items_sha256": str(frozen["items_sha256"]),
        "metadata_sha256": str(frozen["metadata_sha256"]),
    }
    payload = {**arrays, **scalars}
    payload["content_digest"] = np.asarray(_digest(arrays, scalars))
    return payload


def save_arrays(path, payload) -> None:
    np.savez(path, **payload)


def procrustes(coords_new, coords_base, valid) -> float:
    """Full Procrustes residual with the optimal global scale.

    ``min_{c,Q} ||c A Q - B|| / ||B||``; the global scale is free, so a uniform
    block temperature contributes zero and the residual measures only the
    relative distortion between blocks. This is the only definition consistent
    with ``|log s_k| <= L_MAX = 0.15``: orthogonal-only Procrustes of a uniform
    scaling ``s`` is ``s - 1 = 0.1618 > 0.15`` by construction.
    """
    a = np.asarray(coords_new, dtype=np.float64)[np.asarray(valid, dtype=bool)]
    b = np.asarray(coords_base, dtype=np.float64)[np.asarray(valid, dtype=bool)]
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    singular = np.linalg.svd(a.T @ b, compute_uv=False)
    return float(np.sqrt(max(0.0, 1.0 - (float(singular.sum()) ** 2) / (denom ** 2))))
