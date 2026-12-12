from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import connected_components
ROOT = Path(__file__).resolve().parents[3]
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_v49_heatkernel_rq"
sys.path.insert(0, str(TREE))
import graphrecip as GR, heatkernel as HK

def main() -> None:
    graph = GR.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz")
    a = GR.reciprocal_adjacency(graph)
    deg = np.asarray(a.sum(1)).ravel()
    valid = deg > 0
    av = a[valid][:, valid]
    ncomp, _ = connected_components(av, directed=False)
    l, _, _ = HK.symmetric_normalized_laplacian(av)
    t = float(np.exp(-0.34287735595967994))
    values, _, weights = HK.heat_kernel(l, t, 64)
    _, _, weights_one = HK.heat_kernel(l, 1.0, 64)
    out = {
        "valid_nodes": int(valid.sum()),
        "weak_components": int(ncomp),
        "topk": 64,
        "zero_modes_at_least": int(ncomp),
        "lambda_min": float(values.min()),
        "lambda_max": float(values.max()),
        "weight_min": float(weights.min()),
        "weight_max": float(weights.max()),
        "max_abs_weight_minus_one": float(np.abs(weights - 1.0).max()),
        "t_effect_max_abs": float(np.abs(weights - weights_one).max()),
        "heat_time": t,
        "degenerate": bool(ncomp >= 64 and float(np.abs(weights - 1.0).max()) < 1e-9),
    }
    (ROOT / "results/research/issue1120/DEGENERACY.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
