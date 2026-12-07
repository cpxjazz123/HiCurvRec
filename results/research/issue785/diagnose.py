"""Issue #785 diagnosis: v5 / v10 kernel fields and a closed-form v11 amplitude map.

Read-only. Fits the bounded asymmetric logistic

    m(z) = A - (A+B) * sigmoid(-(z - z0) / tau)

to the frozen v5 amplitude transfer ``y = ln(K_v5)/g`` over the 230,728 wedge edges of the
frozen #572 calibration, for the v5 score composition (unsigned |c| weights, local 0.2) and
for the v10 signed composition.  The fit is one deterministic least-squares call; no random
initialisation and no seed, so the constants are reproducible.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[3]
V10 = ROOT / "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v10_rq"
V5 = ROOT / "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v5_rq"
sys.path.insert(0, str(V5))
sys.path.insert(0, str(V10))
import graphwedge as GW  # noqa: E402  (identical in both trees)
import geokernel_v10_wedge as K10  # noqa: E402
import geokernel_v5 as K5  # noqa: E402


def composition(blocks, sigmas, curvatures, signed: bool, block_weight: float):
    b = np.asarray(blocks, dtype=np.float64)
    s = np.asarray(sigmas, dtype=np.float64)
    c = np.asarray(curvatures, dtype=np.float64)
    r = (b / s.reshape(1, -1)) ** 2
    d_full = np.sqrt((b * b).sum(axis=1) + 1e-12)
    q25 = float(np.quantile(d_full, 0.25))
    s_abs = 1.0 - (d_full / q25) ** 2
    s_global = 1.0 - r.mean(axis=1)
    w = c / np.abs(c).sum() if signed else np.abs(c) / np.abs(c).sum()
    s_block = (w.reshape(1, -1) * (1.0 - r)).sum(axis=1)
    return K10.ABS_WEIGHT * s_abs + K10.NORM_WEIGHT * s_global + block_weight * s_block


def logistic(z, L, H, c, w):
    """Monotone increasing bounded map: L at -inf, H at +inf, centre c, scale w."""
    return L + (H - L) / (1.0 + np.exp(-(np.asarray(z) - c) / w))


def fit_exact(z, y, anchors=(0.05, 0.50, 0.9271, 0.99)):
    """Solve the four-parameter logistic through four calibrated quantile anchors.

    The neutral anchor is the calibrated damped share ``1 - enhanced_share``, where the
    transfer crosses zero by definition, so the map's K = 1 boundary lands on the frozen
    split instead of being an artefact of a squared-error fit.
    """
    q = np.asarray(anchors, dtype=np.float64)
    zq = np.quantile(z, q)
    yq = np.quantile(y, q)
    yq[2] = 0.0
    lo = np.array([-10.0, 0.10, float(z.min()) - 2.0, 0.05])
    hi = np.array([-1.0, 5.00, float(z.max()) + 2.0, 20.0])
    p0 = np.clip(np.array([float(y.min()), float(y.max()), float(zq[1]), 2.0]),
                 lo + 1e-9, hi - 1e-9)
    res = least_squares(lambda p: logistic(zq, *p) - yq, p0,
                        bounds=(lo, hi), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=50000)
    return res.x, {
        "anchors": q.tolist(), "anchor_z": zq.tolist(), "anchor_y": yq.tolist(),
        "anchor_rms": float(np.sqrt(np.mean(res.fun ** 2))),
        "anchor_max_abs": float(np.max(np.abs(res.fun))),
        "nfev": int(res.nfev),
    }


def fit_envelope(z, y, anchors=(0.05, 0.50, 0.9271)):
    """Solve the logistic with the high asymptote pinned to the calibrated transfer maximum.

    Pinning H at ``max(ln K_v5)/g`` keeps the enhancement envelope physical (K never exceeds
    the v5 maximum) and leaves three parameters for the low asymptote, centre and scale, which
    are solved through the 5%, 50% and neutral calibrated anchors.
    """
    q = np.asarray(anchors, dtype=np.float64)
    zq = np.quantile(z, q)
    yq = np.quantile(y, q)
    yq[2] = 0.0
    H = float(y.max())
    lo = np.array([-12.0, float(z.min()) - 2.0, 0.05])
    hi = np.array([-0.5, float(z.max()) + 2.0, 20.0])

    def resid(p):
        return logistic(zq, p[0], H, p[1], p[2]) - yq

    p0 = np.clip(np.array([float(y.min()), float(zq[1]), 2.0]), lo + 1e-9, hi - 1e-9)
    res = least_squares(resid, p0, bounds=(lo, hi), xtol=1e-15, ftol=1e-15, gtol=1e-15,
                        max_nfev=50000)
    params = np.array([res.x[0], H, res.x[1], res.x[2]])
    return params, {
        "anchors": q.tolist(), "anchor_z": zq.tolist(), "anchor_y": yq.tolist(),
        "fixed_H": H,
        "anchor_rms": float(np.sqrt(np.mean(res.fun ** 2))),
        "anchor_max_abs": float(np.max(np.abs(res.fun))),
        "nfev": int(res.nfev),
    }


def fit_quantile(z, y, anchors=(0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.927, 0.98)):
    """Fit the same bounded logistic to quantile anchors, i.e. in probability space.

    Every anchor has the same weight, so the neutral crossing (where m = 0) is driven by the
    calibrated enhanced/damped split instead of by the bulk squared error.
    """
    q = np.asarray(anchors, dtype=np.float64)
    zq = np.quantile(z, q)
    yq = np.quantile(y, q)
    lo = np.array([-8.0, 0.20, float(z.min()), 0.05])
    hi = np.array([-2.0, 1.50, float(z.max()), 10.0])
    p0 = np.clip(np.array([float(y.min()), float(y.max()), float(np.median(z)),
                           float(np.subtract(*np.quantile(z, [0.75, 0.25]))) or 1.0]),
                 lo + 1e-9, hi - 1e-9)
    res = least_squares(lambda p: logistic(zq, *p) - yq, p0,
                        bounds=(lo, hi), xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=20000)
    return res.x, {
        "anchors": q.tolist(),
        "anchor_z": zq.tolist(),
        "anchor_y": yq.tolist(),
        "anchor_rms": float(np.sqrt(np.mean(res.fun ** 2))),
        "anchor_max_abs": float(np.max(np.abs(res.fun))),
        "nfev": int(res.nfev),
        "bounds": {"lo": lo.tolist(), "hi": hi.tolist()},
    }


def fit(z, y):
    """Bounded least squares with explicit low/high asymptotes (L < H, w > 0)."""
    lo = np.array([-8.0, 0.20, float(z.min()), 0.05])
    hi = np.array([-2.0, 1.00, float(z.max()), 10.0])
    p0 = np.clip(np.array([float(y.min()), float(y.max()), float(np.median(z)),
                           float(np.subtract(*np.quantile(z, [0.75, 0.25]))) or 1.0]),
                 lo + 1e-9, hi - 1e-9)
    res = least_squares(lambda p: logistic(z, *p) - y, p0,
                        bounds=(lo, hi), xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=20000)
    return res.x, {
        "rms": float(np.sqrt(np.mean(res.fun ** 2))),
        "max_abs": float(np.max(np.abs(res.fun))),
        "r2": float(1.0 - np.sum(res.fun ** 2) / np.sum((y - y.mean()) ** 2)),
        "nfev": int(res.nfev),
        "bounds": {"lo": lo.tolist(), "hi": hi.tolist()},
        "at_bound": [bool(abs(p - b) < 1e-6) for p, b in zip(res.x, lo)]
                    + [bool(abs(p - b) < 1e-6) for p, b in zip(res.x, hi)],
    }


def q(k):
    return {f"q{int(x*100):02d}": float(np.quantile(k, x))
            for x in (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)}


def main() -> None:
    cal = K10.load_calibration()
    graph = GW.load_undirected(ROOT.joinpath(*GW.GRAPH_REL))
    a = GW.motif_matrix(graph)[0]
    _, _, blocks = K10._edge_block_distances(a, cal)
    c = np.asarray(cal["curvatures"], dtype=np.float64)
    gain = float(cal["gain"])
    sigmas = np.array([np.quantile(blocks[:, k], 0.5) for k in range(blocks.shape[1])])

    k5 = K5.kernel_value(blocks, sigmas, c, gain)
    y = np.log(k5) / gain
    z5 = composition(blocks, sigmas, c, signed=False, block_weight=0.2)
    z10 = composition(blocks, sigmas, c, signed=True, block_weight=1.0)
    k10 = K10.kernel_value(blocks, sigmas, c, gain)

    p5, fit5 = fit(z5, y)
    p10, fit10 = fit(z10, y)
    pq5, fitq5 = fit_quantile(z5, y)
    pq10, fitq10 = fit_quantile(z10, y)
    pe5, fite5 = fit_exact(z5, y)
    pv5, fitv5 = fit_envelope(z5, y)
    out = {
        "schema": "genrec.issue785.diagnosis/1",
        "edges": int(len(k5)),
        "calibration": {"sha256": cal["sha256"], "curvatures": c.tolist(),
                        "sigmas": sigmas.tolist(), "gain": gain},
        "k5": {"min": float(k5.min()), "mean": float(k5.mean()), "max": float(k5.max()),
               "enhanced_share": float((k5 > 1).mean()), **q(k5)},
        "k10": {"min": float(k10.min()), "mean": float(k10.mean()), "max": float(k10.max()),
                "enhanced_share": float((k10 > 1).mean()), **q(k10)},
        "score_v5": {"form": "2.0*s_abs + 0.5*s_global + 0.2*sum(|c|/sum|c|)(1-r)",
                     "min": float(z5.min()), "mean": float(z5.mean()), "max": float(z5.max()), **q(z5)},
        "score_v10": {"form": "2.0*s_abs + 0.5*s_global + 1.0*sum(c/sum|c|)(1-r)",
                      "min": float(z10.min()), "mean": float(z10.mean()), "max": float(z10.max()), **q(z10)},
        "transfer_v5": {"min": float(y.min()), "mean": float(y.mean()), "max": float(y.max()), **q(y)},
        "fit_v5_score": {"params": {"L": float(p5[0]), "H": float(p5[1]), "c": float(p5[2]),
                                    "w": float(p5[3])}, **fit5},
        "fit_v10_score": {"params": {"L": float(p10[0]), "H": float(p10[1]), "c": float(p10[2]),
                                     "w": float(p10[3])}, **fit10},
        "fitq_v5_score": {"params": {"L": float(pq5[0]), "H": float(pq5[1]), "c": float(pq5[2]),
                                     "w": float(pq5[3])}, **fitq5},
        "fitq_v10_score": {"params": {"L": float(pq10[0]), "H": float(pq10[1]), "c": float(pq10[2]),
                                      "w": float(pq10[3])}, **fitq10},
        "fite_v5_score": {"params": {"L": float(pe5[0]), "H": float(pe5[1]), "c": float(pe5[2]),
                                     "w": float(pe5[3])}, **fite5},
        "fitv_v5_score": {"params": {"L": float(pv5[0]), "H": float(pv5[1]), "c": float(pv5[2]),
                                     "w": float(pv5[3])}, **fitv5},
        "correlation": {
            "z5_vs_y_pearson": float(stats.pearsonr(z5, y).statistic),
            "z5_vs_y_spearman": float(stats.spearmanr(z5, y).statistic),
            "z10_vs_y_pearson": float(stats.pearsonr(z10, y).statistic),
            "z10_vs_y_spearman": float(stats.spearmanr(z10, y).statistic),
            "k10_vs_k5_pearson": float(stats.pearsonr(k10, k5).statistic),
            "k10_vs_k5_spearman": float(stats.spearmanr(k10, k5).statistic),
        },
    }
    for name, (z, p) in (("v5_score", (z5, p5)), ("v10_score", (z10, p10)),
                         ("q_v5_score", (z5, pq5)), ("q_v10_score", (z10, pq10)),
                         ("e_v5_score", (z5, pe5)), ("v_v5_score", (z5, pv5))):
        k = np.exp(gain * logistic(z, *p))
        key = ("fitq_" + name[2:]) if name.startswith("q_") else (
            ("fite_" + name[2:]) if name.startswith("e_") else (
                ("fitv_" + name[2:]) if name.startswith("v_") else ("fit_" + name)))
        out[key]["kernel"] = {
            "min": float(k.min()), "mean": float(k.mean()), "max": float(k.max()),
            "enhanced_share": float((k > 1).mean()), **q(k)}
        out[key]["vs_v5"] = {
            "relative_gt_10pct": float((np.abs(k - k5) / np.maximum(k5, 1e-12) > 0.10).mean()),
            "sign_agreement": float((np.sign(k - 1) == np.sign(k5 - 1)).mean()),
            "spearman": float(stats.spearmanr(k, k5).statistic),
        }
    (ROOT / "results/research/issue785/FIT.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("fit_v5_score", "fit_v10_score",
                                          "fitq_v5_score", "fitq_v10_score", "correlation")}, indent=1))


if __name__ == "__main__":
    main()
