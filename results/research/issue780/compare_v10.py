"""Issue #780: v10 kernel-field and target comparison against v5/v9."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
V10 = ROOT / "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v10_rq"
V5 = ROOT / "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v5_rq"
sys.path.insert(0, str(V10))
sys.path.insert(0, str(V5))
import graphwedge as GW  # noqa: E402
import geokernel_v10_wedge as K10  # noqa: E402
import geokernel_v5 as K5  # noqa: E402


def procrustes(a: np.ndarray, b: np.ndarray) -> dict:
    ac = a - a.mean(axis=0, keepdims=True)
    bc = b - b.mean(axis=0, keepdims=True)
    na = np.linalg.norm(ac)
    nb = np.linalg.norm(bc)
    u, s, vt = np.linalg.svd(bc.T @ ac)
    r = u @ vt
    scale = s.sum() / (nb ** 2)
    fitted = scale * bc @ r
    return {"scale": float(scale),
            "residual_frobenius": float(np.linalg.norm(ac - fitted) / na)}


def main() -> None:
    graph = GW.load_undirected(ROOT.joinpath(*GW.GRAPH_REL))
    cal = K10.load_calibration()
    a = GW.motif_matrix(graph)[0]
    _, _, blocks = K10._edge_block_distances(a, cal)
    c = np.asarray(cal["curvatures"], dtype=np.float64)
    gain = float(cal["gain"])
    sigmas = np.asarray([np.quantile(blocks[:, k], 0.5) for k in range(blocks.shape[1])])
    k5 = K5.kernel_value(blocks, sigmas, c, gain)
    k10 = K10.kernel_value(blocks, sigmas, c, gain)

    v5 = np.load(ROOT / "results/research/issue751/graphwedge_geokernel_v5_coords.npz")
    v9 = np.load(ROOT / "results/research/issue777/graphwedge_geokernel_v9_coords.npz")
    v10 = np.load(ROOT / "results/research/issue780/graphwedge_geokernel_v10_coords.npz")
    valid = (np.asarray(v5["valid"], dtype=bool) & np.asarray(v9["valid"], dtype=bool)
             & np.asarray(v10["valid"], dtype=bool))
    c5 = np.asarray(v5["coords"], dtype=np.float64)[valid]
    out = {
        "schema": "genrec.issue780.v10_comparison/1",
        "edges": int(len(k5)),
        "kernel_correlation_v10_v5": {
            "pearson": float(stats.pearsonr(k10, k5).statistic),
            "spearman": float(stats.spearmanr(k10, k5).statistic),
        },
        "divergence_v10_v5": {
            "relative_gt_10pct": float((np.abs(k10 - k5) / np.maximum(k5, 1e-12) > .10).mean()),
            "sign_disagreement_share": float((((k10 > 1) & (k5 < 1))
                                              | ((k10 < 1) & (k5 > 1))).mean()),
        },
        "target_procrustes_onto_v5": {
            "v9_residual": procrustes(c5, np.asarray(v9["coords"], dtype=np.float64)[valid]),
            "v10_residual": procrustes(c5, np.asarray(v10["coords"], dtype=np.float64)[valid]),
        },
        "kernel": {
            "v5": {"min": float(k5.min()), "mean": float(k5.mean()), "max": float(k5.max())},
            "v10": {"min": float(k10.min()), "mean": float(k10.mean()), "max": float(k10.max()),
                    "enhanced_share": float((k10 > 1).mean()),
                    "damped_share": float((k10 < 1).mean())},
        },
    }
    path = ROOT / "results/research/issue780/V10_COMPARISON.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
