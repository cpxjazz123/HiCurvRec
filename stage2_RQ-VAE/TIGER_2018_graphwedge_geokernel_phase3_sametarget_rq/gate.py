"""Issue #1053 safe-fallback gate prototype (read-only analysis device).

The gate decides whether the v23 curvature kernel may be applied to a motif
target.  It is deliberately fail-closed:

    activate = mechanism_wired
               AND graph_regime_probe_passed
               AND curvature_norm > 0
               AND gain > 0
               AND coverage >= COVERAGE_MIN
               AND condition_number <= CONDITION_NUMBER_MAX
               AND effective_rank >= EFFECTIVE_RANK_MIN

``off_target`` returns the frozen Euclidean target arrays unchanged; it performs
no arithmetic and no multiplication by 1.0.

No motif name, motif table or per-motif constant is used.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

import numpy as np

SCHEMA = "genrec.issue1053.safe_fallback_gate/1"
SIGNAL_SCHEMA = "genrec.issue1053.gate_signals/1"

# Pre-registered structural thresholds.  See SAFE_FALLBACK_DESIGN.md.
CONDITION_NUMBER_MAX = 1.30
COVERAGE_MIN = 0.50
EFFECTIVE_RANK_MIN = 30.0
CURVATURE_NORM_MIN = 1e-12
GAIN_MIN = 1e-12

# v23 calibration constants (frozen in the archived modules).
ASYMMETRY_REF = 0.14184212840073654
TRANSITION_LOW = 0.265
TRANSITION_WIDTH = 0.02
ABS_WEIGHT = 2.0
NORM_WEIGHT = 0.5
LOCAL_WEIGHT = 0.2


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: np.array(data[key], copy=True) for key in data.files}


def _as_mapping(value, label: str) -> dict[str, np.ndarray]:
    if isinstance(value, (str, Path)):
        return _load_npz(Path(value))
    if isinstance(value, Mapping):
        return {key: np.array(value[key], copy=True) for key in value}
    raise TypeError(f"{label} must be a path or a mapping of arrays")


def _negative_mass(curvatures: np.ndarray) -> float:
    c = np.asarray(curvatures, dtype=np.float64)
    return float(np.clip(-c, 0.0, None).sum() / (np.abs(c).sum() + 1e-30))


def _anisotropy(curvatures: np.ndarray) -> float:
    c = np.abs(np.asarray(curvatures, dtype=np.float64))
    mean = float(c.mean())
    return 0.0 if mean <= 0.0 else float(c.std() / mean)


def signals(target, calibration, *, gain: float = 0.0) -> dict:
    """Return the pre-registered target/calibration signals.

    ``target`` must provide ``coords`` (n x d) and ``valid`` (n,).
    ``calibration`` must provide ``curvatures`` (4,).
    """
    target_arrays = _as_mapping(target, "target")
    calibration_arrays = _as_mapping(calibration, "calibration")

    coords = np.asarray(target_arrays["coords"], dtype=np.float64)
    valid = np.asarray(target_arrays["valid"], dtype=bool)
    if coords.ndim != 2 or valid.shape != (coords.shape[0],):
        raise ValueError("target coords/valid shape mismatch")
    if not valid.any():
        raise ValueError("target has no valid row")

    curvatures = np.asarray(calibration_arrays["curvatures"], dtype=np.float64)
    if curvatures.shape != (4,):
        raise ValueError("calibration must provide four curvatures")
    if not np.isfinite(curvatures).all():
        raise ValueError("calibration curvatures are not finite")

    x = coords[valid]
    singular = np.linalg.svd(x, compute_uv=False)
    eigenvalues = singular**2
    total = float(eigenvalues.sum())
    if total <= 0.0:
        raise ValueError("target has zero spectral energy")
    curvature_norm = float(np.linalg.norm(curvatures))
    negative_mass = _negative_mass(curvatures)
    rho = negative_mass / ASYMMETRY_REF
    alpha = float(np.clip(rho * np.exp(-((rho - 1.0) ** 2)), 0.0, 1.0))
    anisotropy = _anisotropy(curvatures)
    w = float(np.clip((anisotropy - TRANSITION_LOW) / TRANSITION_WIDTH, 0.0, 1.0))
    gate = float(1.0 - np.exp(-(max(rho - 1.0, 0.0) ** 2)))
    abs_weight = float(ABS_WEIGHT * (1.0 - gate) * (1.0 - w))
    local_weight = float((1.0 - w) * (LOCAL_WEIGHT + (1.0 - LOCAL_WEIGHT) * gate) + w * 1.0)

    return {
        "schema": SIGNAL_SCHEMA,
        "n_valid": int(x.shape[0]),
        "coverage": float(valid.mean()),
        "condition_number": float(singular[0] / singular[-1]),
        "effective_rank": float((eigenvalues.sum() ** 2) / (eigenvalues**2).sum()),
        "top_k_energy": {
            str(k): float(eigenvalues[:k].sum() / total) for k in (1, 2, 4, 8, 16, 30, 32)
        },
        "curvature_norm": curvature_norm,
        "negative_mass": negative_mass,
        "alpha_asymmetry": alpha,
        "anisotropy": anisotropy,
        "w_score_transition": w,
        "signed_local_gate": gate,
        "effective_abs_weight": abs_weight,
        "effective_norm_weight": float(NORM_WEIGHT),
        "effective_local_weight": local_weight,
        "gain": float(gain),
        "finite": bool(
            np.isfinite(
                [
                    curvature_norm, negative_mass, alpha, anisotropy, w, gate,
                    abs_weight, local_weight, float(gain),
                ]
            ).all()
        ),
    }


def should_activate(
    signal: Mapping,
    *,
    mechanism_wired: bool = False,
    graph_regime_probe_passed: bool = False,
) -> dict:
    """Fail-closed decision with an explicit reason for every OFF path."""
    checks = [
        ("mechanism_not_wired", bool(mechanism_wired)),
        ("graph_regime_probe_not_passed", bool(graph_regime_probe_passed)),
        ("signal_not_finite", bool(signal.get("finite", False))),
        ("zero_curvature", float(signal.get("curvature_norm", 0.0)) >= CURVATURE_NORM_MIN),
        ("zero_gain", float(signal.get("gain", 0.0)) >= GAIN_MIN),
        ("coverage_below_min", float(signal.get("coverage", 0.0)) >= COVERAGE_MIN),
        (
            "condition_number_above_max",
            float(signal.get("condition_number", float("inf"))) <= CONDITION_NUMBER_MAX,
        ),
        (
            "effective_rank_below_min",
            float(signal.get("effective_rank", 0.0)) >= EFFECTIVE_RANK_MIN,
        ),
    ]
    for reason, passed in checks:
        if not passed:
            return {"schema": SCHEMA, "activate": False, "reason": reason, "checks": dict(checks)}
    return {"schema": SCHEMA, "activate": True, "reason": "well_conditioned", "checks": dict(checks)}


def off_target(frozen_target, *, expected_sha256: str | None = None) -> dict[str, np.ndarray]:
    """Return the frozen Euclidean target arrays bitwise, with no arithmetic.

    If a path is given and ``expected_sha256`` is supplied, the file hash is
    verified before loading.  The returned ``content_digest`` is the archived
    digest, not a recomputed approximation.
    """
    if isinstance(frozen_target, (str, Path)):
        path = Path(frozen_target)
        actual = _sha256(path)
        if expected_sha256 is not None and actual != expected_sha256:
            raise ValueError(f"frozen target sha256 mismatch: {actual} != {expected_sha256}")
        return _load_npz(path)
    if isinstance(frozen_target, Mapping):
        return {key: np.array(frozen_target[key], copy=True) for key in frozen_target}
    raise TypeError("frozen_target must be a path or a mapping of arrays")


def identity(frozen_target) -> dict:
    """Identity of the OFF path, for the trainer's target identity record."""
    arrays = off_target(frozen_target)
    digest = np.asarray(arrays["content_digest"]).item()
    path = str(frozen_target) if isinstance(frozen_target, (str, Path)) else None
    payload = {
        "schema": SCHEMA,
        "branch": "OFF",
        "kernel_active": False,
        "kernel_weight_all_one": True,
        "content_digest": str(digest),
        "target_path": path,
    }
    if path is not None:
        payload["target_sha256"] = _sha256(Path(path))
    return payload


def gain_from_stats(path) -> float:
    """Read the archived calibration gain (zero-curvature minus adaptive)."""
    payload = json.loads(Path(path).read_text())
    audits = payload["audit"]["audits"]
    zero = float(audits["zero_curvature"]["raw"]["log_distortion"])
    adaptive = float(audits["adaptive"]["raw"]["log_distortion"])
    return max(0.0, (zero - adaptive) / zero) if zero > 0 else 0.0
