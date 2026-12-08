"""Issue #635: orthogonal-Procrustes curvature/euclidean target fusion."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def rank_gate(rho_zero: float, rho_adaptive: float, loss_zero: float, loss_adaptive: float) -> tuple[float, float, float]:
    rho_zero = float(rho_zero); rho_adaptive = float(rho_adaptive)
    loss_zero = float(loss_zero); loss_adaptive = float(loss_adaptive)
    g_rank = max(0.0, rho_adaptive - rho_zero) / max(1.0 - rho_zero, 1e-8)
    g_dist = 0.0 if loss_zero <= 0 else 1.0 - loss_adaptive / loss_zero
    if g_dist <= 0.0 or g_rank <= 0.0:
        return 0.0, g_rank, g_dist
    return min(1.0, g_rank / g_dist), g_rank, g_dist


def procrustes_rotate(z_curv: np.ndarray, z_euc: np.ndarray, valid: np.ndarray):
    zc = np.asarray(z_curv, dtype=np.float64); ze = np.asarray(z_euc, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if zc.shape != ze.shape or valid.shape != (zc.shape[0],):
        raise ValueError("procrustes input shape mismatch")
    if zc.ndim != 2 or zc.shape[1] != 32:
        raise ValueError("procrustes expects rank-32 coordinates")
    a = zc[valid].T @ ze[valid]
    u, _, vt = np.linalg.svd(a, full_matrices=False)
    r = u @ vt
    aligned = zc @ r
    ortho_err = float(np.max(np.abs(r.T @ r - np.eye(r.shape[0]))))
    def _cos(a0, b0):
        an = a0[valid]; bn = b0[valid]
        na = np.linalg.norm(an, axis=1); nb = np.linalg.norm(bn, axis=1)
        denom = np.maximum(na * nb, 1e-12)
        return float(np.mean(np.sum(an * bn, axis=1) / denom))
    return r, aligned, ortho_err, _cos(zc, ze), _cos(aligned, ze)


def fuse_targets(z_euc: np.ndarray, z_curv_aligned: np.ndarray, valid: np.ndarray, lam: float) -> np.ndarray:
    ze = np.asarray(z_euc, dtype=np.float64); zc = np.asarray(z_curv_aligned, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool); lam = float(lam)
    if not 0.0 <= lam <= 1.0:
        raise ValueError("fusion lambda must lie in [0, 1]")
    out = ze.copy()
    out[valid] = (1.0 - lam) * ze[valid] + lam * zc[valid]
    return out


def load_stats(path: Path) -> tuple[float, float, float, float]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    audits = data["audit"]["audits"]
    zero = audits["zero_curvature"]["raw"]; adaptive = audits["adaptive"]["raw"]
    return (float(zero["spearman"]), float(adaptive["spearman"]),
            float(zero["log_distortion"]), float(adaptive["log_distortion"]))
