"""Synthetic zero-flow proof for the issue #1160 v61 diffusion operator.

This is an operator-level check only. It does not read Phase-1 data, train, or
export SIDs; the real zero-flow assertion must still be run on the frozen target
in the implementation segment.
"""
from __future__ import annotations
import json
import numpy as np
from scipy.linalg import expm


def normalized_laplacian(weights: np.ndarray) -> np.ndarray:
    degree = weights.sum(axis=1)
    if np.any(degree <= 0):
        raise ValueError("isolated node")
    inv = 1.0 / np.sqrt(degree)
    return np.eye(weights.shape[0]) - (weights * inv[:, None] * inv[None, :])


def eta_from_curvature(kappa: np.ndarray) -> float:
    kappa = np.asarray(kappa, dtype=np.float64)
    scale = float(np.mean(np.abs(kappa)))
    if float(np.ptp(kappa)) <= 1e-15 or scale == 0.0:
        return 0.0
    return 1.0 / scale


def target(weights: np.ndarray, curvature: np.ndarray, t0: np.ndarray) -> np.ndarray:
    eta = eta_from_curvature(curvature)
    w = np.exp(-eta * np.abs(curvature))
    # curvature is edge-indexed; build the same symmetric graph with w on edges.
    base = np.zeros_like(weights)
    iu, ju = np.nonzero(np.triu(weights, k=1))
    edge_w = weights[iu, ju]
    if len(edge_w) != len(w):
        raise ValueError("edge curvature length mismatch")
    base[iu, ju] = edge_w * w
    base = base + base.T
    l0 = normalized_laplacian(weights)
    lk = normalized_laplacian(base)
    lam = float(np.linalg.eigvalsh(l0)[-1])
    t = 1.0 / lam if lam > 0 else 0.0
    h0 = expm(-t * l0)
    hk = expm(-t * lk)
    return t0 + (hk - h0) @ t0


def main() -> None:
    n = 6
    w = np.zeros((n, n))
    for i in range(n):
        j = (i + 1) % n
        w[i, j] = w[j, i] = 1.0
    rng = np.random.default_rng(42)
    t0 = rng.normal(size=(n, 3))
    edge = np.array([1.0] * n)
    cases = {
        "eta_zero": np.zeros_like(edge),
        "all_kappa_zero": np.zeros_like(edge),
        "all_kappa_constant": np.full_like(edge, 0.7),
    }
    out = {}
    for name, kappa in cases.items():
        candidate = target(w, kappa, t0)
        out[name] = {
            "eta": eta_from_curvature(kappa),
            "array_equal": bool(np.array_equal(candidate, t0)),
            "max_abs_diff": float(np.max(np.abs(candidate - t0))),
        }
    out["pass"] = all(v["array_equal"] for k, v in out.items() if k != "pass")
    print(json.dumps(out, indent=2))
    if not out["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
