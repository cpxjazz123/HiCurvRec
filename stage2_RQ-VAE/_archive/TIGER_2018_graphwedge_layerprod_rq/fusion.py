"""Issue #636: rank-efficiency gate for two native-axis readout heads."""
from __future__ import annotations

import json
from pathlib import Path


def rank_gate(rho_zero: float, rho_adaptive: float, loss_zero: float, loss_adaptive: float) -> tuple[float, float, float]:
    rho_zero = float(rho_zero); rho_adaptive = float(rho_adaptive)
    loss_zero = float(loss_zero); loss_adaptive = float(loss_adaptive)
    g_rank = max(0.0, rho_adaptive - rho_zero) / max(1.0 - rho_zero, 1e-8)
    g_dist = 0.0 if loss_zero <= 0 else 1.0 - loss_adaptive / loss_zero
    if g_dist <= 0.0 or g_rank <= 0.0:
        return 0.0, g_rank, g_dist
    return min(1.0, g_rank / g_dist), g_rank, g_dist


def load_stats(path: Path) -> tuple[float, float, float, float]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    audits = data["audit"]["audits"]
    zero = audits["zero_curvature"]["raw"]; adaptive = audits["adaptive"]["raw"]
    return (float(zero["spearman"]), float(adaptive["spearman"]),
            float(zero["log_distortion"]), float(adaptive["log_distortion"]))


def active_axes(lam: float) -> str:
    if lam <= 0.0:
        return "euc_only"
    if lam >= 1.0:
        return "curv_only"
    return "dual_axis"
