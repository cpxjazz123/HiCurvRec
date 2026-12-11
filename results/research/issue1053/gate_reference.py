"""Independent reference for the gate's spectral signals.

The production gate uses ``np.linalg.svd`` on ``coords[valid]``.  This reference
uses the eigendecomposition of the Gram matrix ``X.T @ X``; the two paths are
mathematically equivalent but numerically different, so agreement is evidence
that the signal implementation is not a tautology.
"""
from __future__ import annotations

import numpy as np

ASYMMETRY_REF = 0.14184212840073654
TRANSITION_LOW = 0.265
TRANSITION_WIDTH = 0.02
ABS_WEIGHT = 2.0
NORM_WEIGHT = 0.5
LOCAL_WEIGHT = 0.2


def reference_signals(target, calibration, *, gain: float = 0.0) -> dict:
    coords = np.asarray(target["coords"], dtype=np.float64)
    valid = np.asarray(target["valid"], dtype=bool)
    x = coords[valid]
    gram = x.T @ x
    eigenvalues = np.linalg.eigvalsh(gram)
    eigenvalues = np.sort(np.clip(eigenvalues, 0.0, None))[::-1]
    total = float(eigenvalues.sum())
    if total <= 0.0:
        raise ValueError("zero spectral energy")
    positive = eigenvalues[eigenvalues > 0.0]
    if positive.size == 0:
        raise ValueError("no positive eigenvalue")
    condition_number = float(np.sqrt(positive[0] / positive[-1]))
    effective_rank = float((eigenvalues.sum() ** 2) / (eigenvalues**2).sum())

    curvatures = np.asarray(calibration["curvatures"], dtype=np.float64)
    negative_mass = float(np.maximum(-curvatures, 0.0).sum() / (np.abs(curvatures).sum() + 1e-30))
    rho = negative_mass / ASYMMETRY_REF
    alpha = float(np.clip(rho * np.exp(-((rho - 1.0) ** 2)), 0.0, 1.0))
    absolute = np.abs(curvatures)
    mean = float(absolute.mean())
    anisotropy = 0.0 if mean <= 0.0 else float(absolute.std() / mean)
    w = float(np.clip((anisotropy - TRANSITION_LOW) / TRANSITION_WIDTH, 0.0, 1.0))
    gate = float(1.0 - np.exp(-(max(rho - 1.0, 0.0) ** 2)))
    return {
        "n_valid": int(x.shape[0]),
        "coverage": float(valid.mean()),
        "condition_number": condition_number,
        "effective_rank": effective_rank,
        "top_k_energy": {
            str(k): float(eigenvalues[:k].sum() / total) for k in (1, 2, 4, 8, 16, 30, 32)
        },
        "curvature_norm": float(np.linalg.norm(curvatures)),
        "negative_mass": negative_mass,
        "alpha_asymmetry": alpha,
        "anisotropy": anisotropy,
        "w_score_transition": w,
        "signed_local_gate": gate,
        "effective_abs_weight": float(ABS_WEIGHT * (1.0 - gate) * (1.0 - w)),
        "effective_norm_weight": float(NORM_WEIGHT),
        "effective_local_weight": float(
            (1.0 - w) * (LOCAL_WEIGHT + (1.0 - LOCAL_WEIGHT) * gate) + w * 1.0
        ),
        "gain": float(gain),
    }
