"""Issue #794 diagnosis: one curvature-adaptive analytic kernel (v12) on graphm3 and graphwedge.

The unified map blends the v7 balanced continuous kernel (all-positive curvature) with the v11
asymmetric affine kernel (negative curvature mass) through a continuous curvature-asymmetry
fraction.  This script measures, on both frozen calibrations, the kernel-field agreement and the
RANK=32 target Procrustes residual against the respective reference targets:

* graphm3 vs the v7 target (#761),
* graphwedge vs the v11 target (#785),
* graphm4 vs the v11 target (#787), diagnostic only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[3]
M3_V7 = ROOT / "stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v7_rq"
WEDGE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v11_rq"
M4 = ROOT / "stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v11_rq"

ABS_WEIGHT = 2.0
NORM_WEIGHT = 0.5
LOCAL_WEIGHT = 0.2
AFFINE_INTERCEPT = -0.2781295756934051
AFFINE_SLOPE = 0.26995379986688933
ENVELOPE_LO = -4.513937995365573
ENVELOPE_HI = 0.505098691380538
DECAY_CAP = 1.0
ASYMMETRY_REF = 0.14184212840073654     # negative-curvature mass of the #572 wedge calibration
CURVATURE_REFERENCE_NORM = 1.0255434117250204   # ‖c‖ of the #572 graphm3 calibration


def asymmetry(curvatures) -> float:
    """Negative-curvature mass fraction: zero for all-positive manifolds, 1 at the wedge ref."""
    c = np.asarray(curvatures, dtype=np.float64)
    return float(np.clip(-c, 0.0, None).sum() / (np.abs(c).sum() + 1e-30))


def kernel_v12(blocks, sigmas, curvatures, gain, cur_ref_norm=CURVATURE_REFERENCE_NORM):
    b = np.asarray(blocks, dtype=np.float64)
    s = np.asarray(sigmas, dtype=np.float64)
    c = np.asarray(curvatures, dtype=np.float64)
    if gain == 0.0 or np.all(c == 0.0):
        return np.ones(b.shape[0])
    alpha = float(np.clip(asymmetry(c) / ASYMMETRY_REF, 0.0, 1.0))
    weight = 1.0 - alpha
    r = (b / s.reshape(1, -1)) ** 2
    d_full = np.sqrt((b * b).sum(axis=1) + 1e-12)
    q25 = float(np.quantile(d_full, 0.25))
    q50 = float(np.quantile(d_full, 0.50))
    scale = weight * q50 + alpha * q25
    s_abs = 1.0 - (d_full / (scale + 1e-12)) ** 2
    s_global = 1.0 - r.mean(axis=1)
    w = np.abs(c) / (np.abs(c).sum() + 1e-30)
    s_local = (w.reshape(1, -1) * (1.0 - r)).sum(axis=1)
    z = ABS_WEIGHT * s_abs + NORM_WEIGHT * s_global + LOCAL_WEIGHT * s_local
    f_bal = DECAY_CAP * z / (DECAY_CAP + np.abs(z) + 1e-30)
    m_asym = np.clip(AFFINE_INTERCEPT + AFFINE_SLOPE * z, ENVELOPE_LO, ENVELOPE_HI)
    m = weight * f_bal + alpha * m_asym
    g_eff = float(gain) * float(np.clip(np.linalg.norm(c) / cur_ref_norm, 0.0, 1.0))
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
    q = {f"q{int(x*100):02d}": float(np.quantile(k, x)) for x in (0.05, 0.25, 0.5, 0.75, 0.95)}
    return {"min": float(k.min()), "mean": float(k.mean()), "max": float(k.max()),
            "enhanced_share": float((k > 1).mean()), "damped_share": float((k < 1).mean()), **q}


def compare(k_new, k_ref):
    return {"relative_gt_10pct": float((np.abs(k_new - k_ref) / np.maximum(k_ref, 1e-12) > .10).mean()),
            "sign_agreement": float((np.sign(k_new - 1) == np.sign(k_ref - 1)).mean()),
            "max_abs": float(np.max(np.abs(k_new - k_ref)))}


def main() -> None:
    out = {"schema": "genrec.issue794.diagnosis/1",
           "constants": {"asymmetry_ref": ASYMMETRY_REF,
                         "curvature_reference_norm": CURVATURE_REFERENCE_NORM,
                         "affine": [AFFINE_INTERCEPT, AFFINE_SLOPE, ENVELOPE_LO, ENVELOPE_HI],
                         "decay_cap": DECAY_CAP},
           "arms": {}}

    # --- graphm3: must reproduce the v7 balanced kernel and target ---
    sys.path.insert(0, str(M3_V7))
    import geokernel_v7_m3 as K7  # noqa: E402
    import zero_diag as ZD7  # noqa: E402
    import graphm3 as GM3  # noqa: E402
    import graphcoord as GC3  # noqa: E402
    cal = K7.load_calibration()
    graph = GC3.load_adjacency(ROOT.joinpath(*GC3.GRAPH_REL))
    a = GM3.triangle_adjacency(graph)
    _, _, blocks = K7._edge_block_distances(a, cal)
    sigmas = np.array([np.quantile(blocks[:, k], 0.5) for k in range(blocks.shape[1])])
    k7 = K7.kernel_value(blocks, sigmas, cal["curvatures"], cal["gain"])
    k12 = kernel_v12(blocks, sigmas, cal["curvatures"], cal["gain"])
    adj = a.copy(); adj.data = np.asarray(adj.data, dtype=np.float64) * k12
    adj.setdiag(0.0); adj.eliminate_zeros()
    adj = ((adj + adj.T) * 0.5).tocsr(); adj.eliminate_zeros()
    ids = np.asarray(np.load(ROOT.joinpath(*GC3.ITEMS_REL)), dtype=np.int64)
    arrays, _ = ZD7.build_arrays(adj, ids, seed=42, rank=32)
    v7 = np.load(ROOT / "results/research/issue761/graphm3_geokernel_v7_coords.npz")
    valid = np.asarray(arrays["valid"], dtype=bool) & np.asarray(v7["valid"], dtype=bool)
    out["arms"]["graphm3"] = {
        "alpha": float(np.clip(asymmetry(cal["curvatures"]) / ASYMMETRY_REF, 0, 1)),
        "kernel_v12": stats(k12), "kernel_v7": stats(k7),
        "field_vs_v7": compare(k12, k7),
        "procrustes_vs_v7": procrustes(np.asarray(v7["coords"], float)[valid],
                                       np.asarray(arrays["coords"], float)[valid]),
        "shared_valid": int(valid.sum()),
    }
    del sys.modules["geokernel_v7_m3"], sys.modules["zero_diag"], sys.modules["graphm3"], sys.modules["graphcoord"]
    sys.path.pop(0)

    # --- graphwedge: must reproduce the v11 asymmetric kernel and target ---
    sys.path.insert(0, str(WEDGE))
    import geokernel_v11_wedge as K11  # noqa: E402
    import zero_diag as ZDW  # noqa: E402
    import graphwedge as GW  # noqa: E402
    import graphcoord as GCW  # noqa: E402
    calw = K11.load_calibration()
    graphw = GW.load_undirected(ROOT.joinpath(*GW.GRAPH_REL))
    aw = GW.motif_matrix(graphw)[0]
    _, _, blocksw = K11._edge_block_distances(aw, calw)
    sigmasw = np.array([np.quantile(blocksw[:, k], 0.5) for k in range(blocksw.shape[1])])
    k11 = K11.kernel_value(blocksw, sigmasw, calw["curvatures"], calw["gain"])
    k12w = kernel_v12(blocksw, sigmasw, calw["curvatures"], calw["gain"])
    adjw = aw.copy(); adjw.data = np.asarray(adjw.data, dtype=np.float64) * k12w
    adjw.setdiag(0.0); adjw.eliminate_zeros()
    adjw = ((adjw + adjw.T) * 0.5).tocsr(); adjw.eliminate_zeros()
    idsw = np.asarray(np.load(ROOT.joinpath(*GCW.ITEMS_REL)), dtype=np.int64)
    arraysw, _ = ZDW.build_arrays(adjw, idsw, seed=42, rank=32)
    v11w = np.load(ROOT / "results/research/issue785/graphwedge_geokernel_v11_coords.npz")
    validw = np.asarray(arraysw["valid"], dtype=bool) & np.asarray(v11w["valid"], dtype=bool)
    out["arms"]["graphwedge"] = {
        "alpha": float(np.clip(asymmetry(calw["curvatures"]) / ASYMMETRY_REF, 0, 1)),
        "kernel_v12": stats(k12w), "kernel_v11": stats(k11),
        "field_vs_v11": compare(k12w, k11),
        "procrustes_vs_v11": procrustes(np.asarray(v11w["coords"], float)[validw],
                                        np.asarray(arraysw["coords"], float)[validw]),
        "shared_valid": int(validw.sum()),
    }
    del sys.modules["geokernel_v11_wedge"], sys.modules["zero_diag"], sys.modules["graphwedge"], sys.modules["graphcoord"]
    sys.path.pop(0)

    # --- graphm4: diagnostic only (all-positive curvature -> balanced branch) ---
    sys.path.insert(0, str(M4))
    import geokernel_v11_m4 as K11m4  # noqa: E402
    import zero_diag as ZDM  # noqa: E402
    import graphm4 as GM4  # noqa: E402
    import graphcoord as GCM  # noqa: E402
    calm = K11m4.load_calibration()
    graphm = GCM.load_adjacency(ROOT.joinpath(*GCM.GRAPH_REL))
    am = GM4.square_motif_adjacency(graphm)
    _, _, blocksm = K11m4._edge_block_distances(am, calm)
    sigmasm = np.array([np.quantile(blocksm[:, k], 0.5) for k in range(blocksm.shape[1])])
    k11m = K11m4.kernel_value(blocksm, sigmasm, calm["curvatures"], calm["gain"])
    k12m = kernel_v12(blocksm, sigmasm, calm["curvatures"], calm["gain"])
    adjm = am.copy(); adjm.data = np.asarray(adjm.data, dtype=np.float64) * k12m
    adjm.setdiag(0.0); adjm.eliminate_zeros()
    adjm = ((adjm + adjm.T) * 0.5).tocsr(); adjm.eliminate_zeros()
    idsm = np.asarray(np.load(ROOT.joinpath(*GCM.ITEMS_REL)), dtype=np.int64)
    arraysm, _ = ZDM.build_arrays(adjm, idsm, seed=42, rank=32)
    v11m = np.load(ROOT / "results/research/issue787/graphm4_geokernel_v11_coords.npz")
    validm = np.asarray(arraysm["valid"], dtype=bool) & np.asarray(v11m["valid"], dtype=bool)
    out["arms"]["graphm4"] = {
        "alpha": float(np.clip(asymmetry(calm["curvatures"]) / ASYMMETRY_REF, 0, 1)),
        "kernel_v12": stats(k12m), "kernel_v11": stats(k11m),
        "field_vs_v11": compare(k12m, k11m),
        "procrustes_vs_v11": procrustes(np.asarray(v11m["coords"], float)[validm],
                                        np.asarray(arraysm["coords"], float)[validm]),
        "shared_valid": int(validm.sum()),
    }

    (ROOT / "results/research/issue794/DIAGNOSIS.json").write_text(json.dumps(out, indent=2) + "\n")
    for arm, row in out["arms"].items():
        print(arm, "alpha=%.6f" % row["alpha"],
              "procrustes=%.6f" % row["procrustes_vs_v7" if "procrustes_vs_v7" in row else "procrustes_vs_v11"]["residual_frobenius"],
              row.get("field_vs_v7", row.get("field_vs_v11")))


if __name__ == "__main__":
    main()
