"""Issue #785 candidate: polynomial-logistic amplitude map (smooth, bounded, no table).

    mu(z) = b0 + b1 z + b2 z^2 + b3 z^3          (logit coordinate, LS on the calibrated transfer)
    m(z)  = Lb + (Hb - Lb) * sigmoid(mu(z))
    K     = exp(gain * m(z))

The cubic adds the shoulder a single logistic cannot represent; monotonicity is checked on the
calibrated score range.  Envelope constants Lb/Hb are the calibrated transfer extremes padded
to keep the logit finite.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
V10 = ROOT / "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v10_rq"
V5 = ROOT / "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v5_rq"
sys.path.insert(0, str(V5))
sys.path.insert(0, str(V10))
import graphwedge as GW  # noqa: E402
import graphcoord as GC  # noqa: E402
import zero_diag as ZD  # noqa: E402
import geokernel_v10_wedge as K10  # noqa: E402
import geokernel_v5 as K5  # noqa: E402


def procrustes(a, b):
    ac = a - a.mean(axis=0, keepdims=True)
    bc = b - b.mean(axis=0, keepdims=True)
    na, nb = np.linalg.norm(ac), np.linalg.norm(bc)
    u, s, vt = np.linalg.svd(bc.T @ ac)
    fitted = (s.sum() / nb ** 2) * bc @ (u @ vt)
    return {"scale": float(s.sum() / nb ** 2),
            "residual_frobenius": float(np.linalg.norm(ac - fitted) / na)}


def q(k):
    return {f"q{int(x*100):02d}": float(np.quantile(k, x)) for x in (0.05, 0.25, 0.5, 0.75, 0.95)}


def main() -> None:
    cal = K10.load_calibration()
    graph = GW.load_undirected(ROOT.joinpath(*GW.GRAPH_REL))
    item_ids = np.asarray(np.load(ROOT.joinpath(*GC.ITEMS_REL)), dtype=np.int64)
    a = GW.motif_matrix(graph)[0]
    _, _, blocks = K10._edge_block_distances(a, cal)
    c = np.asarray(cal["curvatures"], dtype=np.float64)
    gain = float(cal["gain"])
    sigmas = np.array([np.quantile(blocks[:, k], 0.5) for k in range(blocks.shape[1])])
    r = (blocks / sigmas.reshape(1, -1)) ** 2
    d_full = np.sqrt((blocks * blocks).sum(axis=1) + 1e-12)
    q25 = float(np.quantile(d_full, 0.25))
    s_abs = 1.0 - (d_full / q25) ** 2
    s_global = 1.0 - r.mean(axis=1)
    w = np.abs(c) / np.abs(c).sum()
    s_local = (w.reshape(1, -1) * (1.0 - r)).sum(axis=1)
    z = K10.ABS_WEIGHT * s_abs + K10.NORM_WEIGHT * s_global + 0.2 * s_local

    k5 = K5.kernel_value(blocks, sigmas, c, gain)
    y = np.log(k5) / gain
    Lb, Hb = -4.8, 0.7
    t = np.log((y - Lb) / (Hb - y))
    coef = np.polyfit(z, t, 3)
    mu = np.polyval(coef, z)
    dmu = np.polyval(np.polyder(coef), np.linspace(z.min(), z.max(), 4096))
    monotone = bool(np.all(dmu > 0))
    m = Lb + (Hb - Lb) / (1.0 + np.exp(-mu))
    k = np.exp(gain * m)

    adj = a.copy()
    adj.data = np.asarray(adj.data, dtype=np.float64) * k
    adj.setdiag(0.0); adj.eliminate_zeros()
    adj = ((adj + adj.T) * 0.5).tocsr(); adj.eliminate_zeros()
    arrays, _ = ZD.build_arrays(adj, item_ids, seed=42, rank=32)

    e5 = np.load(ROOT / "results/research/issue751/graphwedge_geokernel_v5_coords.npz")
    v5v = np.asarray(e5["valid"], dtype=bool)
    v5c = np.asarray(e5["coords"], dtype=np.float64)
    coords = np.asarray(arrays["coords"], dtype=np.float64)
    valid = np.asarray(arrays["valid"], dtype=bool) & v5v
    out = {
        "schema": "genrec.issue785.cubic_logistic/1",
        "edges": int(len(z)),
        "envelope": {"Lb": Lb, "Hb": Hb, "y_min": float(y.min()), "y_max": float(y.max())},
        "coefficients_desc": [float(x) for x in coef],
        "monotone_on_calibration": monotone,
        "transfer_fit": {"rms": float(np.sqrt(np.mean((mu - t) ** 2))),
                         "max_abs": float(np.max(np.abs(mu - t)))},
        "kernel": {"min": float(k.min()), "mean": float(k.mean()), "max": float(k.max()),
                   "enhanced_share": float((k > 1).mean()), **q(k)},
        "vs_v5": {"relative_gt_10pct": float((np.abs(k - k5) / np.maximum(k5, 1e-12) > 0.10).mean()),
                  "sign_agreement": float((np.sign(k - 1) == np.sign(k5 - 1)).mean()),
                  "spearman": float(__import__("scipy").stats.spearmanr(k, k5).statistic)},
        "procrustes_vs_v5": procrustes(v5c[valid], coords[valid]),
        "valid": int(np.asarray(arrays["valid"], dtype=bool).sum()),
        "target_digest": str(arrays["content_digest"]),
    }
    (ROOT / "results/research/issue785/CUBIC.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
