"""Issue #1089: m4 pure-manifold L3 residual target.

The Phase-1 target stays the L1/L2 graph-coordinate target bitwise.  The ON
path builds ``K_geo`` and ``T_on`` from the m4 graph and #553 calibration, and
the L3 codebook target is

    r = T_on - T_phase1     (valid rows only, peak-scaled to 1)

``g=0`` or all-zero curvatures makes ``r == 0`` and leaves the Phase-1 target
unchanged.  No additive L3 bias, no token/usage/trigram, no post-hoc.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

import geokernel_v2_m4 as GK

SCHEMA = "genrec.issue1089.m4_v2_l3residual/1"
RULE_ID = "target.m4.v2.pure_manifold_l3_residual"
DEFAULT_GAIN = 0.1


def _sha256_array(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def load_l1_graph(path):
    """Canonical graph loader kept out of the trainer to satisfy the graph contract."""
    return GK.load_graph(path)


def load_calibration(path=None):
    return GK.load_calibration(path)


def gate_value(gain: float, curvatures) -> float:
    c = np.asarray(curvatures, dtype=np.float64)
    if not np.isfinite(gain) or gain < 0.0:
        raise ValueError("gain must be finite and non-negative")
    return 0.0 if float(gain) == 0.0 or np.all(c == 0.0) else 1.0


def edge_kernel(graph, calibration: dict, *, gain: float) -> dict:
    return GK.edge_kernel(graph, calibration, gain=gain)


def build_targets(phase1_coords, phase1_valid, graph, item_ids, calibration, *,
                  phase1_path=None, gain: float = DEFAULT_GAIN) -> dict:
    X0 = np.asarray(phase1_coords, dtype=np.float32)
    mask = np.asarray(phase1_valid, dtype=bool)
    ids = np.asarray(item_ids, dtype=np.int64)
    if X0.ndim != 2 or X0.shape[1] != 32:
        raise ValueError("Phase-1 coords must be [items, 32]")
    if mask.shape != (X0.shape[0],) or ids.shape != (X0.shape[0],):
        raise ValueError("Phase-1 mask/item shape mismatch")
    if gain < 0.0 or not np.isfinite(gain):
        raise ValueError("gain must be finite and non-negative")

    zero_curvature = bool(np.all(np.asarray(calibration["curvatures"]) == 0.0))
    arrays, identity = GK.build_target(graph, ids, calibration=calibration, gain=float(gain))
    on_coords = np.asarray(arrays["coords"], dtype=np.float32)
    on_valid = np.asarray(arrays["valid"], dtype=bool)
    if on_coords.shape != X0.shape or on_valid.shape != mask.shape:
        raise ValueError("ON target shape mismatch")

    with np.load(phase1_path, allow_pickle=False) as frozen:
        frozen_coords = np.asarray(frozen["coords"], dtype=np.float32)
        frozen_valid = np.asarray(frozen["valid"], dtype=bool)
        frozen_digest = str(frozen["content_digest"].item())
    l1_l2_bitwise = bool(
        np.array_equal(X0, frozen_coords) and np.array_equal(mask, frozen_valid)
    )

    residual = np.zeros_like(X0, dtype=np.float32)
    valid_rows = mask & on_valid
    residual[valid_rows] = on_coords[valid_rows] - X0[valid_rows]
    residual_peak = float(np.abs(residual[valid_rows]).max()) if np.any(valid_rows) else 0.0
    residual_scale = 1.0
    if residual_peak > 0.0:
        residual_scale = 1.0 / residual_peak
        residual[valid_rows] *= np.float32(residual_scale)

    kernel = GK.edge_kernel(graph, calibration, gain=float(gain))
    weights = np.asarray(kernel["weights"], dtype=np.float64)
    if weights.size == 0 or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("K_geo must be finite and strictly positive")

    residual_digest = _sha256_array(residual)
    active = bool(gain > 0.0 and not zero_curvature)
    target_digest = (
        hashlib.sha256((frozen_digest + residual_digest).encode()).hexdigest()
        if active else frozen_digest
    )
    return {
        "schema": SCHEMA,
        "rule_id": RULE_ID,
        "gain": float(gain),
        "zero_curvature": zero_curvature,
        "items": int(X0.shape[0]),
        "valid": int(mask.sum()),
        "on_valid": int(on_valid.sum()),
        "phase1_valid": int(mask.sum()),
        "frozen_digest": frozen_digest,
        "target_digest": target_digest,
        "l1_l2_bitwise_phase1": l1_l2_bitwise,
        "phase1_path": str(phase1_path),
        "calibration_path": str(calibration["path"]),
        "calibration_sha256": str(calibration["sha256"]),
        "curvatures": [float(value) for value in np.asarray(calibration["curvatures"])],
        "kernel_min": float(weights.min()),
        "kernel_max": float(weights.max()),
        "kernel_mean": float(weights.mean()),
        "kernel_weight_all_one": bool(np.all(weights == 1.0)),
        "kernel_active": bool(active and not np.all(weights == 1.0)),
        "on_identity": dict(identity),
        "residual": residual,
        "residual_peak_before_scale": residual_peak,
        "residual_scale": residual_scale,
        "on_coords": on_coords,
    }


def l3_target_loss(predicted, target, valid, *, strength: float = 1.0):
    """MSE on valid items; the target is a detached constant."""
    import torch

    mask = valid.to(dtype=torch.bool)
    if mask.sum() == 0:
        return predicted.sum() * 0.0
    return float(strength) * torch.nn.functional.mse_loss(predicted[mask], target[mask])
