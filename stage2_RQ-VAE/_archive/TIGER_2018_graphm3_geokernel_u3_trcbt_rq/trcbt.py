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


def centered_directions(curvatures):
    """Block directions with the uniform (global-scale) component removed."""
    c = np.asarray(curvatures, dtype=np.float64)
    norm = float(np.linalg.norm(c))
    d = c / (norm + EPS)
    return d - d.mean()


def log_scales(curvatures, gamma: float = GAMMA):
    d = centered_directions(curvatures)
    return np.clip(kappa(curvatures) * float(gamma) * d, -L_MAX, L_MAX)


def scales(curvatures, gamma: float = GAMMA):
    return np.exp(log_scales(curvatures, gamma))


def torch_scales(curvatures, gamma: float = GAMMA):
    import torch
    c = torch.as_tensor(curvatures, dtype=torch.float64)
    norm = torch.linalg.vector_norm(c)
    d = c / (norm + EPS)
    d = d - d.mean()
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


def _scaled_coords(frozen: dict, scales_vector) -> np.ndarray:
    coords = np.asarray(frozen["coords"], dtype=np.float64).copy()
    for k, value in enumerate(scales_vector):
        coords[:, k * BLOCK:(k + 1) * BLOCK] *= float(value)
    return coords


def _trust_metrics(frozen: dict, scales_vector):
    coords = _scaled_coords(frozen, scales_vector)
    base = np.asarray(frozen["coords"], dtype=np.float64)
    valid = np.asarray(frozen["valid"], dtype=bool)
    a = coords[valid]
    b = base[valid]
    u, _, vt = np.linalg.svd(a.T @ b)
    orth = float(np.linalg.norm(a @ u @ vt - b) / np.linalg.norm(b))
    raw_delta = float(np.linalg.norm(a - b) / np.linalg.norm(b))
    return orth, raw_delta


def trust_region_scales(frozen: dict, curvatures, gamma: float = GAMMA):
    """Scale vector projected onto the hard region: orth <= L_MAX and raw delta <= L_MAX.

    The projection multiplies the centred log-scales by one shared alpha in (0, 1];
    alpha is 1 whenever the unprojected scales already satisfy both bounds. It adds
    no per-block constant: only the pre-registered ``L_MAX`` enters.
    """
    log_s = log_scales(curvatures, gamma)
    if is_degenerate(curvatures, gamma):
        ones = np.ones(4)
        return log_s, ones, 1.0, _trust_metrics(frozen, ones)
    scales_unprojected = np.exp(log_s)
    orth, raw_delta = _trust_metrics(frozen, scales_unprojected)
    alpha = 1.0
    if orth > L_MAX or raw_delta > L_MAX:
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            trial = np.exp(mid * log_s)
            trial_orth, trial_raw = _trust_metrics(frozen, trial)
            if trial_orth <= L_MAX and trial_raw <= L_MAX:
                lo = mid
            else:
                hi = mid
        alpha = lo
    final_log = alpha * log_s
    final_scales = np.exp(final_log)
    orth, raw_delta = _trust_metrics(frozen, final_scales)
    return final_log, final_scales, float(alpha), (orth, raw_delta)


def build_arrays(frozen: dict, curvatures, gamma: float = GAMMA):
    """Return the target NPZ payload; degenerate inputs return the frozen payload."""
    keys = ("raw", "coords", "mu", "sd", "valid", "item_ids", "content_digest",
            "seed", "rank", "second_order", "graph_sha256", "train_sha256",
            "items_sha256", "metadata_sha256")
    payload = {key: np.array(frozen[key], copy=True) for key in keys}
    if is_degenerate(curvatures, gamma):
        return payload
    _, s, _, _ = trust_region_scales(frozen, curvatures, gamma)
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


def orthogonal_procrustes(coords_new, coords_base, valid) -> float:
    """Primary metric: ``min_Q ||A Q - B|| / ||B||`` with no global scale."""
    a = np.asarray(coords_new, dtype=np.float64)[np.asarray(valid, dtype=bool)]
    b = np.asarray(coords_base, dtype=np.float64)[np.asarray(valid, dtype=bool)]
    u, _, vt = np.linalg.svd(a.T @ b)
    residual = a @ u @ vt - b
    return float(np.linalg.norm(residual) / np.linalg.norm(b))


def full_procrustes(coords_new, coords_base, valid) -> float:
    """Secondary metric with a free optimal global scale (reported, not sole gate)."""
    a = np.asarray(coords_new, dtype=np.float64)[np.asarray(valid, dtype=bool)]
    b = np.asarray(coords_base, dtype=np.float64)[np.asarray(valid, dtype=bool)]
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    singular = np.linalg.svd(a.T @ b, compute_uv=False)
    return float(np.sqrt(max(0.0, 1.0 - (float(singular.sum()) ** 2) / (denom ** 2))))


def raw_delta(coords_new, coords_base, valid) -> float:
    a = np.asarray(coords_new, dtype=np.float64)[np.asarray(valid, dtype=bool)]
    b = np.asarray(coords_base, dtype=np.float64)[np.asarray(valid, dtype=bool)]
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))
