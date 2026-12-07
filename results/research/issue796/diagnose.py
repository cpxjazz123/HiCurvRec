"""Issue #796 diagnosis: widen the balanced branch of the v12 kernel on graphm3 (v13).

v13 keeps the v12 score and regime weight; it only changes the balanced branch: the score is
standardised by its robust scale and the amplitude bound is the frozen wedge gain divided by the
running gain, so the balanced branch's saturated log-amplitude matches the wedge branch's unit
amplitude scale.  The asymmetric branch (alpha = 1) is untouched.

Measured on the frozen calibrations: kernel distributions (with std), the rank-32 SVD spectrum and
effective rank of the built targets, the Procrustes residual of graphm3-v13 against graphm3-v12 and
of graphwedge-v13 against graphwedge-v11 (< 0.05 required).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[3]
M3_V12 = ROOT / "stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v12_rq"
WEDGE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v11_rq"

ABS_WEIGHT = 2.0
NORM_WEIGHT = 0.5
LOCAL_WEIGHT = 0.2
AFFINE_INTERCEPT = -0.2781295756934051
AFFINE_SLOPE = 0.26995379986688933
ENVELOPE_LO = -4.513937995365573
ENVELOPE_HI = 0.505098691380538
ASYMMETRY_REF = 0.14184212840073654
WEDGE_GAIN_REF = 0.40509366091111926
CURVATURE_REFERENCE_NORM = 1.0255434117250204


def asymmetry(c):
    c = np.asarray(c, dtype=np.float64)
    return float(np.clip(np.clip(-c, 0, None).sum() / (np.abs(c).sum() + 1e-30) / ASYMMETRY_REF, 0, 1))


def score_parts(b, s, c, alpha):
    r = (b / s.reshape(1, -1)) ** 2
    d = np.sqrt((b * b).sum(axis=1) + 1e-12)
    q25 = float(np.quantile(d, 0.25))
    q50 = float(np.quantile(d, 0.50))
    scale = (1.0 - alpha) * q50 + alpha * q25
    s_abs = 1.0 - (d / (scale + 1e-12)) ** 2
    s_global = 1.0 - r.mean(axis=1)
    w = np.abs(c) / (np.abs(c).sum() + 1e-30)
    s_local = (w.reshape(1, -1) * (1.0 - r)).sum(axis=1)
    return ABS_WEIGHT * s_abs + NORM_WEIGHT * s_global + LOCAL_WEIGHT * s_local


def kernel_v13(b, s, c, gain, cur_ref_norm=CURVATURE_REFERENCE_NORM):
    b = np.asarray(b, dtype=np.float64); s = np.asarray(s, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    if gain == 0.0 or np.all(c == 0.0):
        return np.ones(b.shape[0])
    alpha = asymmetry(c)
    z = score_parts(b, s, c, alpha)
    robust = float((np.quantile(z, 0.75) - np.quantile(z, 0.25)) / 1.349)
    robust = max(robust, 1e-6)
    u = z / robust
    cap = WEDGE_GAIN_REF / gain
    f_bal = cap * u / (cap + np.abs(u))
    m_asym = np.clip(AFFINE_INTERCEPT + AFFINE_SLOPE * z, ENVELOPE_LO, ENVELOPE_HI)
    m = (1.0 - alpha) * f_bal + alpha * m_asym
    g_eff = gain * float(np.clip(np.linalg.norm(c) / cur_ref_norm, 0.0, 1.0))
    return np.exp(np.clip(g_eff * m, -50.0, 50.0))


def procrustes(a, b):
    ac = a - a.mean(axis=0, keepdims=True)
    bc = b - b.mean(axis=0, keepdims=True)
    na, nb = np.linalg.norm(ac), np.linalg.norm(bc)
    u, s, vt = np.linalg.svd(bc.T @ ac)
    fitted = (s.sum() / nb ** 2) * bc @ (u @ vt)
    return {"scale": float(s.sum() / nb ** 2),
            "residual_frobenius": float(np.linalg.norm(ac - fitted) / na)}


def stats(k):
    k = np.asarray(k, dtype=np.float64)
    return {"min": float(k.min()), "q25": float(np.quantile(k, .25)),
            "q50": float(np.quantile(k, .5)), "q75": float(np.quantile(k, .75)),
            "max": float(k.max()), "mean": float(k.mean()), "std": float(k.std()),
            "enhanced_share": float((k > 1).mean()), "damped_share": float((k < 1).mean())}


def spectrum(g):
    from scipy.sparse.linalg import svds
    vals = svds(g.astype(np.float64), k=32, which="LM", v0=np.ones(g.shape[0]), tol=1e-10)[1]
    vals = np.sort(vals)[::-1]
    eff = float(vals.sum() ** 2 / (vals ** 2).sum())
    return {"top10": [float(x) for x in vals[:10]], "effective_rank": eff}


def build(G, adj, weights, item_ids, ZD):
    out = adj.copy(); out.data = np.asarray(out.data, dtype=np.float64) * weights
    out.setdiag(0.0); out.eliminate_zeros()
    out = ((out + out.T) * 0.5).tocsr(); out.eliminate_zeros()
    arrays, diag = ZD.build_arrays(out, item_ids, seed=42, rank=32)
    return arrays, out


def main() -> None:
    out = {"schema": "genrec.issue796.diagnosis/1",
           "constants": {"asymmetry_ref": ASYMMETRY_REF, "wedge_gain_ref": WEDGE_GAIN_REF,
                         "curvature_reference_norm": CURVATURE_REFERENCE_NORM,
                         "affine": [AFFINE_INTERCEPT, AFFINE_SLOPE, ENVELOPE_LO, ENVELOPE_HI]},
           "arms": {}}

    # ---------- graphm3: v12 vs v13 ----------
    sys.path.insert(0, str(M3_V12))
    import geokernel_v12_m3 as K12  # noqa: E402
    import zero_diag as ZD3  # noqa: E402
    import graphm3 as GM3  # noqa: E402
    import graphcoord as GC3  # noqa: E402
    cal = K12.load_calibration()
    graph = GC3.load_adjacency(ROOT.joinpath(*GC3.GRAPH_REL))
    a = GM3.triangle_adjacency(graph)
    _, _, blocks = K12._edge_block_distances(a, cal)
    sig = np.array([np.quantile(blocks[:, k], 0.5) for k in range(blocks.shape[1])])
    ids = np.asarray(np.load(ROOT.joinpath(*GC3.ITEMS_REL)), dtype=np.int64)
    k12 = K12.kernel_value(blocks, sig, cal["curvatures"], cal["gain"])
    k13 = kernel_v13(blocks, sig, cal["curvatures"], cal["gain"])
    arr12, adj12 = build(GC3, a, k12, ids, ZD3)
    arr13, adj13 = build(GC3, a, k13, ids, ZD3)
    _, g12, _ = ZD3.zero_diag_diffusion_matrix(adj12)
    _, g13, _ = ZD3.zero_diag_diffusion_matrix(adj13)
    valid = np.asarray(arr12["valid"], dtype=bool) & np.asarray(arr13["valid"], dtype=bool)
    z = score_parts(blocks, sig, cal["curvatures"], asymmetry(cal["curvatures"]))
    out["arms"]["graphm3"] = {
        "alpha": asymmetry(cal["curvatures"]),
        "gain": cal["gain"],
        "score_z": {"min": float(z.min()), "q25": float(np.quantile(z, .25)),
                    "q50": float(np.quantile(z, .5)), "q75": float(np.quantile(z, .75)),
                    "max": float(z.max()), "std": float(z.std())},
        "robust_scale": float((np.quantile(z, .75) - np.quantile(z, .25)) / 1.349),
        "balanced_cap": float(WEDGE_GAIN_REF / cal["gain"]),
        "kernel_v12": stats(k12), "kernel_v13": stats(k13),
        "spectrum_v12": spectrum(g12), "spectrum_v13": spectrum(g13),
        "procrustes_v13_vs_v12m3": procrustes(
            np.asarray(arr12["coords"], float)[valid], np.asarray(arr13["coords"], float)[valid]),
        "procrustes_v13_vs_v7_reference": None,
    }
    v7 = np.load(ROOT / "results/research/issue761/graphm3_geokernel_v7_coords.npz")
    v7v = np.asarray(v7["valid"], dtype=bool) & np.asarray(arr13["valid"], dtype=bool)
    out["arms"]["graphm3"]["procrustes_v13_vs_v7_reference"] = procrustes(
        np.asarray(v7["coords"], float)[v7v], np.asarray(arr13["coords"], float)[v7v])
    del sys.modules["geokernel_v12_m3"], sys.modules["zero_diag"], sys.modules["graphm3"], sys.modules["graphcoord"]
    sys.path.pop(0)

    # graphm3 v11: the over-suppressed predecessor, same calibration and score.
    sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v11_rq"))
    import geokernel_v11_m3 as K11M3  # noqa: E402
    cal11 = K11M3.load_calibration()
    k11m3 = K11M3.kernel_value(blocks, sig, cal11["curvatures"], cal11["gain"])
    out["arms"]["graphm3"]["kernel_v11"] = stats(k11m3)
    del sys.modules["geokernel_v11_m3"]
    sys.path.pop(0)

    # ---------- graphwedge: v13 must stay identical to v11 ----------
    sys.path.insert(0, str(WEDGE))
    import geokernel_v11_wedge as K11  # noqa: E402
    import zero_diag as ZDW  # noqa: E402
    import graphwedge as GW  # noqa: E402
    import graphcoord as GCW  # noqa: E402
    calw = K11.load_calibration()
    graphw = GW.load_undirected(ROOT.joinpath(*GW.GRAPH_REL))
    aw = GW.motif_matrix(graphw)[0]
    _, _, blocksw = K11._edge_block_distances(aw, calw)
    sigw = np.array([np.quantile(blocksw[:, k], 0.5) for k in range(blocksw.shape[1])])
    k11w = K11.kernel_value(blocksw, sigw, calw["curvatures"], calw["gain"])
    k13w = kernel_v13(blocksw, sigw, calw["curvatures"], calw["gain"])
    idsw = np.asarray(np.load(ROOT.joinpath(*GCW.ITEMS_REL)), dtype=np.int64)
    arr13w, _ = build(GCW, aw, k13w, idsw, ZDW)
    v11w = np.load(ROOT / "results/research/issue785/graphwedge_geokernel_v11_coords.npz")
    validw = np.asarray(arr13w["valid"], dtype=bool) & np.asarray(v11w["valid"], dtype=bool)
    out["arms"]["graphwedge"] = {
        "alpha": asymmetry(calw["curvatures"]),
        "kernel_v11": stats(k11w), "kernel_v13": stats(k13w),
        "field_max_abs": float(np.max(np.abs(k13w - k11w))),
        "procrustes_v13_vs_v11": procrustes(
            np.asarray(v11w["coords"], float)[validw], np.asarray(arr13w["coords"], float)[validw]),
    }

    (ROOT / "results/research/issue796/DIAGNOSIS.json").write_text(json.dumps(out, indent=2) + "\n")
    for arm, row in out["arms"].items():
        print(arm, "alpha=%.6f" % row["alpha"])
        for key in ("kernel_v12", "kernel_v13", "kernel_v11"):
            if key in row:
                s = row[key]
                print("  %s min/q50/max/mean/std %.4f/%.4f/%.4f/%.4f/%.4f" %
                      (key, s["min"], s["q50"], s["max"], s["mean"], s["std"]))
        print("  procrustes", row.get("procrustes_v13_vs_v11", row.get("procrustes_v13_vs_v12m3")))


if __name__ == "__main__":
    main()
