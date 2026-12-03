"""Issue #513 diagnostic: is the signed curvature identifiable from alpha=0?"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import gyrocurv as GY  # noqa: E402


def d_curve(seed=5):
    torch.manual_seed(seed)
    z = torch.randn(1, 8, dtype=torch.float64)
    w = torch.randn(1, 8, dtype=torch.float64)
    w = w / w.norm()
    out = {}
    for c in (-0.4, -0.3, -0.2, -0.1, -1e-4, -2e-5, 0.0, 2e-5, 1e-4, 0.1, 0.2, 0.3, 0.4):
        out[str(c)] = float(GY.signed_geodesic(z, w, torch.tensor(c, dtype=torch.float64)))
    return out


def fit(target_curvature, seed):
    torch.manual_seed(seed)
    weight = torch.randn(12, 32)
    bias = torch.zeros(12)
    z = torch.randn(16, 32)
    layer = GY.GyroLinear(32, 12)
    with torch.no_grad():
        layer.weight.copy_(weight)
        layer.bias.copy_(bias)
        target = layer(z, torch.full((4,), target_curvature), cold_curvature=False)
    alpha = torch.zeros(4, requires_grad=True)
    opt = torch.optim.Adam([alpha], lr=0.05)
    initial = None
    for _ in range(400):
        c = GY.CMAX_DEFAULT * torch.tanh(alpha)
        loss = (layer(z, c, cold_curvature=False) - target).square().mean()
        if initial is None:
            initial = float(loss.detach())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {"learned_c": [float(v) for v in (GY.CMAX_DEFAULT * torch.tanh(alpha)).detach()],
            "initial_loss": initial, "final_loss": float(loss)}


def main():
    rows = []
    wins = 0
    for seed in range(20):
        neg = fit(-0.3, seed)
        pos = fit(0.3, seed)
        good = max(neg["learned_c"]) < -0.05 and min(pos["learned_c"]) > 0.05
        wins += int(good)
        rows.append({"seed": seed, "negative_target": neg, "positive_target": pos,
                     "correct_sign": good})
    payload = {"d_curve_seed5": d_curve(), "seeds": rows,
               "cases_with_both_signs_correct": wins, "cases": len(rows)}
    print(json.dumps(payload, indent=1))
    print("SUMMARY", json.dumps({"wins": wins, "cases": len(rows)}))


if __name__ == "__main__":
    main()
