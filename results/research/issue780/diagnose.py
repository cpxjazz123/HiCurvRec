"""Issue #780 read-only white-box diagnosis: v9 (2415) vs v5 (2541) on graphwedge.

Compares the two kernel-weight fields on all 230,728 wedge edges, quantifies the
D_full anomaly suppression that v9 dropped, and measures the target-coordinate
Procrustes residual. Also projects the proposed v10 analytic map so the design is
frozen from measured numbers, not tuned after a run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
V9 = ROOT / "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v9_rq"
V5 = ROOT / "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v5_rq"
sys.path.insert(0, str(V9))
sys.path.insert(0, str(V5))
import graphcoord as GC  # noqa: E402
import graphwedge as GW  # noqa: E402
import geokernel_v9_wedge as K9  # noqa: E402
import geokernel_v5 as K5  # noqa: E402


def procrustes(a: np.ndarray, b: np.ndarray) -> dict:
    """Orthogonal+scale Procrustes of b onto a (both centered, same rows)."""
    ac = a - a.mean(axis=0, keepdims=True)
    bc = b - b.mean(axis=0, keepdims=True)
    na = np.linalg.norm(ac)
    nb = np.linalg.norm(bc)
    u, s, vt = np.linalg.svd(bc.T @ ac)
    r = u @ vt
    scale = s.sum() / (nb ** 2)
    fitted = scale * bc @ r
    residual = np.linalg.norm(ac - fitted) / na
    return {"scale": float(scale), "residual_frobenius": float(residual),
            "residual_rms": float(np.sqrt(((ac - fitted) ** 2).mean()))}


def main() -> None:
    graph = GW.load_undirected(ROOT.joinpath(*GW.GRAPH_REL))
    calibration = K9.load_calibration()
    a = GW.motif_matrix(graph)[0]
    _, _, blocks = K9._edge_block_distances(a, calibration)
    c = np.asarray(calibration["curvatures"], dtype=np.float64)
    gain = float(calibration["gain"])
    sigmas = np.asarray([np.quantile(blocks[:, k], 0.5) for k in range(blocks.shape[1])])
    k5 = K5.kernel_value(blocks, sigmas, c, gain)
    k9 = K9.kernel_value(blocks, sigmas, c, gain)
    d_full = np.sqrt((blocks * blocks).sum(axis=1) + 1e-12)
    q25 = float(np.quantile(d_full, 0.25))
    s_abs = 1.0 - (d_full / q25) ** 2
    r = (blocks / sigmas.reshape(1, -1)) ** 2
    s_global = 1.0 - r.mean(axis=1)
    w = c / np.abs(c).sum()
    s_block = (w.reshape(1, -1) * (1.0 - r)).sum(axis=1)

    rel = np.abs(k9 - k5) / np.maximum(k5, 1e-12)
    sign_disagree = ((k9 > 1) & (k5 < 1)) | ((k9 < 1) & (k5 > 1))
    far0 = blocks[:, 0] >= 8.0

    def dist(k):
        return {"min": float(k.min()), "q05": float(np.quantile(k, .05)),
                "q25": float(np.quantile(k, .25)), "q50": float(np.quantile(k, .50)),
                "q75": float(np.quantile(k, .75)), "q95": float(np.quantile(k, .95)),
                "max": float(k.max()), "mean": float(k.mean()),
                "enhanced_share": float((k > 1).mean()), "damped_share": float((k < 1).mean())}

    # Proposed v10 (analytic, no table): z combines v5's joint absolute scale and
    # v9's signed block term with the frozen weights 2.0 / 0.5 / 1.0; the amplitude
    # map is a bounded asymmetric logistic with P=0.5, Q=4.0 and two tau candidates.
    z10 = 2.0 * s_abs + 0.5 * s_global + 1.0 * s_block
    P, Q = 0.5, 4.0
    candidates = {}
    for TAU in (0.5, 3.0):
        z0 = TAU * np.log(P / Q)
        sig = 1.0 / (1.0 + np.exp((z10 - z0) / TAU))  # sigma(-(z-z0)/tau)
        m10 = P - (P + Q) * sig
        k10 = np.exp(np.clip(gain * m10, -50.0, 50.0))
        candidates["tau_%s" % str(TAU).replace(".", "_")] = {
            "tau": TAU, "center": float(z0), "kernel": dist(k10),
            "saturated_share_1e_3": float((np.abs(m10 + Q) < 1e-3).mean()),
        }

    v5_target = np.load(ROOT / "results/research/issue751/graphwedge_geokernel_v5_coords.npz")
    v9_target = np.load(ROOT / "results/research/issue777/graphwedge_geokernel_v9_coords.npz")
    valid = np.asarray(v5_target["valid"], dtype=bool) & np.asarray(v9_target["valid"], dtype=bool)
    proc = procrustes(np.asarray(v9_target["coords"], dtype=np.float64)[valid],
                      np.asarray(v5_target["coords"], dtype=np.float64)[valid])

    out = {
        "schema": "genrec.issue780.diagnosis/1",
        "edges": int(len(k5)),
        "v5": dist(k5),
        "v9": dist(k9),
        "kernel_correlation": {
            "pearson": float(stats.pearsonr(k5, k9).statistic),
            "spearman": float(stats.spearmanr(k5, k9).statistic),
            "log_pearson": float(stats.pearsonr(np.log(k5), np.log(k9)).statistic),
        },
        "divergence": {
            "relative_gt_10pct": float((rel > 0.10).mean()),
            "relative_gt_50pct": float((rel > 0.50).mean()),
            "relative_gt_100pct": float((rel > 1.00).mean()),
            "sign_disagreement_share": float(sign_disagree.mean()),
            "mean_abs_log_ratio": float(np.abs(np.log(k9 / k5)).mean()),
        },
        "joint_scale": {
            "q25_D_full": q25,
            "block0_far_edges_d_ge_8": int(far0.sum()),
            "block0_edges_near_8_21": int(np.isclose(blocks[:, 0], 8.21, atol=0.01).sum()),
            "block0_far_mean_s_abs": float(s_abs[far0].mean()) if far0.any() else None,
            "block0_far_mean_k5": float(k5[far0].mean()) if far0.any() else None,
            "block0_far_mean_k9": float(k9[far0].mean()) if far0.any() else None,
            "v9_floor": float(np.exp(-gain)),
            "v9_floor_edges_share": float((k9 <= np.exp(-gain) * (1 + 1e-9)).mean()),
        },
        "target_procrustes_v9_onto_v5": proc,
        "proposed_v10": {
            "z_quantiles": {q: float(np.quantile(z10, q)) for q in (0.0, .05, .25, .5, .75, .95, 1.0)},
            "P": P, "Q": Q,
            "candidates": candidates,
        },
        "stage3_reference": {
            "v5_hits": 2541, "v9_hits": 2415,
            "v5_L2_given_L1": 0.37277594079672494, "v9_L2_given_L1": 0.34926652381737266,
            "v5_L3_given_L2": 0.7186906019007392, "v9_L3_given_L2": 0.7562529495044833,
        },
    }
    path = ROOT / "results/research/issue780/DIAGNOSIS_V9_VS_V5.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
