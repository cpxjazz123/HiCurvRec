"""Issue #802 diagnosis: K_geo v14 across graphwedge, graphm3, graphm4 and graphrecip.

One analytic kernel function is evaluated with four frozen calibrations and motifs:
alpha = rho*exp(1-rho) with rho = negative_mass/A_ref, balanced branch on the median-centred score,
asymmetric branch on the raw score.  Reports kernel distributions, rank-32 spectra and Procrustes
against the frozen references; graphwedge must reproduce v11, graphm3 must stay within 0.05 of v13,
graphrecip must leave the 98% suppression collapse.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[3]
AREF = 0.14184212840073654
WEDGE_GAIN = 0.40509366091111926
AFFINE_INTERCEPT = -0.2781295756934051
AFFINE_SLOPE = 0.26995379986688933
ENVELOPE_LO = -4.513937995365573
ENVELOPE_HI = 0.505098691380538
ABS_WEIGHT, NORM_WEIGHT, LOCAL_WEIGHT = 2.0, 0.5, 0.2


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
            "enhanced_share": float((k > 1).mean()), "damped_share": float((k < 1).mean()),
            "median_abs_log_deviation": float(np.median(np.abs(np.log(k))))}


def spectrum(g):
    from scipy.sparse.linalg import svds
    vals = svds(g.astype(np.float64), k=32, which="LM", v0=np.ones(g.shape[0]), tol=1e-10)[1]
    vals = np.sort(vals)[::-1]
    return {"top10": [float(x) for x in vals[:10]],
            "effective_rank": float(vals.sum() ** 2 / (vals ** 2).sum())}


def v14_kernel(blocks, sigmas, curvatures, gain, c_ref_norm):
    c = np.asarray(curvatures, dtype=np.float64)
    b = np.asarray(blocks, dtype=np.float64)
    s = np.asarray(sigmas, dtype=np.float64)
    neg = float(np.clip(-c, 0, None).sum() / np.abs(c).sum())
    rho = neg / AREF
    alpha = float(np.clip(rho * np.exp(1.0 - rho), 0.0, 1.0))
    r = (b / s.reshape(1, -1)) ** 2
    d = np.sqrt((b * b).sum(axis=1) + 1e-12)
    scale = (1 - alpha) * float(np.quantile(d, .5)) + alpha * float(np.quantile(d, .25))
    z = (ABS_WEIGHT * (1 - (d / (scale + 1e-12)) ** 2) + NORM_WEIGHT * (1 - r.mean(axis=1))
         + LOCAL_WEIGHT * ((np.abs(c) / np.abs(c).sum()).reshape(1, -1) * (1 - r)).sum(axis=1))
    zb = z - float(np.median(z))
    rs = max(float((np.quantile(zb, .75) - np.quantile(zb, .25)) / 1.349), 1e-6)
    cap = WEDGE_GAIN / gain
    u = zb / rs
    f_bal = cap * u / (cap + np.abs(u))
    m_asym = np.clip(AFFINE_INTERCEPT + AFFINE_SLOPE * z, ENVELOPE_LO, ENVELOPE_HI)
    m = (1 - alpha) * f_bal + alpha * m_asym
    g_eff = gain * float(np.clip(np.linalg.norm(c) / c_ref_norm, 0.0, 1.0))
    return np.exp(np.clip(g_eff * m, -50, 50)), alpha, z


def v13_kernel(blocks, sigmas, curvatures, gain, c_ref_norm):
    """The v13 reference (saturating alpha, uncentred balanced branch) for diagnostics."""
    c = np.asarray(curvatures, dtype=np.float64)
    b = np.asarray(blocks, dtype=np.float64)
    s = np.asarray(sigmas, dtype=np.float64)
    neg = float(np.clip(-c, 0, None).sum() / np.abs(c).sum())
    alpha = float(np.clip(neg / AREF, 0.0, 1.0))
    r = (b / s.reshape(1, -1)) ** 2
    d = np.sqrt((b * b).sum(axis=1) + 1e-12)
    scale = (1 - alpha) * float(np.quantile(d, .5)) + alpha * float(np.quantile(d, .25))
    z = (ABS_WEIGHT * (1 - (d / (scale + 1e-12)) ** 2) + NORM_WEIGHT * (1 - r.mean(axis=1))
         + LOCAL_WEIGHT * ((np.abs(c) / np.abs(c).sum()).reshape(1, -1) * (1 - r)).sum(axis=1))
    rs = max(float((np.quantile(z, .75) - np.quantile(z, .25)) / 1.349), 1e-6)
    cap = WEDGE_GAIN / gain
    u = z / rs
    f_bal = cap * u / (cap + np.abs(u))
    m_asym = np.clip(AFFINE_INTERCEPT + AFFINE_SLOPE * z, ENVELOPE_LO, ENVELOPE_HI)
    m = (1 - alpha) * f_bal + alpha * m_asym
    g_eff = gain * float(np.clip(np.linalg.norm(c) / c_ref_norm, 0.0, 1.0))
    return np.exp(np.clip(g_eff * m, -50, 50))


def build(ZD, adjacency, ids, weights):
    out = sparse.csr_matrix(adjacency).astype(np.float64).copy()
    out.data = np.asarray(out.data, dtype=np.float64) * weights
    out.setdiag(0.0); out.eliminate_zeros()
    out = ((out + out.T) * 0.5).tocsr(); out.eliminate_zeros()
    arrays, diag = ZD.build_arrays(out, ids, seed=42, rank=32)
    return arrays


def clean(tree):
    for mod in ("geokernel_v11_wedge", "geokernel_v13_m3", "geokernel_v13_recip", "geokernel_v11_m4",
                "graphcoord", "graphwedge", "graphm3", "graphm4", "graphrecip",
                "curvdiff_m3", "curvdiff_mixed", "curvdiff_m4", "zero_diag"):
        sys.modules.pop(mod, None)
    sys.path.insert(0, str(ROOT / "stage2_RQ-VAE" / tree))


def main() -> None:
    out = {"schema": "genrec.issue802.diagnosis/1",
           "constants": {"asymmetry_ref": AREF, "wedge_gain_ref": WEDGE_GAIN},
           "arms": {}}

    # ---------------- graphwedge: v14 must reproduce v11 ----------------
    clean("TIGER_2018_graphwedge_geokernel_v11_rq")
    import geokernel_v11_wedge as KW  # noqa: E402
    import graphwedge as GW  # noqa: E402
    import graphcoord as GCW  # noqa: E402
    import zero_diag as ZDW  # noqa: E402
    cal = KW.load_calibration()
    graph = GW.load_undirected(ROOT.joinpath(*GW.GRAPH_REL))
    a = GW.motif_matrix(graph)[0]
    ids = np.asarray(np.load(ROOT.joinpath(*GCW.ITEMS_REL)), dtype=np.int64)
    _, _, blocks = KW._edge_block_distances(a, cal)
    sig = np.array([np.quantile(blocks[:, k], .5) for k in range(blocks.shape[1])])
    kw, alpha, z = v14_kernel(blocks, sig, cal["curvatures"], cal["gain"],
                              np.linalg.norm(cal["curvatures"]))
    arr = build(ZDW, a, ids, kw)
    ref = np.load(ROOT / "results/research/issue785/graphwedge_geokernel_v11_coords.npz")
    v = np.asarray(ref["valid"], bool) & np.asarray(arr["valid"], bool)
    out["arms"]["graphwedge"] = {
        "alpha": alpha, "gain": cal["gain"], "curvatures": cal["curvatures"].tolist(),
        "kernel_v14": stats(kw),
        "kernel_v11": stats(KW.kernel_value(blocks, sig, cal["curvatures"], cal["gain"])),
        "procrustes_v14_vs_v11": procrustes(
            np.asarray(ref["coords"], float)[v], np.asarray(arr["coords"], float)[v]),
        "shared_valid": int(v.sum()),
    }
    sys.path.pop(0)

    # ---------------- graphm3: v14 must stay within 0.05 of v13 ----------------
    clean("TIGER_2018_graphm3_geokernel_v13_rq")
    import geokernel_v13_m3 as KM  # noqa: E402
    import graphm3 as GM3  # noqa: E402
    import graphcoord as GCM  # noqa: E402
    import zero_diag as ZDM  # noqa: E402
    cal = KM.load_calibration()
    graph = GCM.load_adjacency(ROOT.joinpath(*GCM.GRAPH_REL))
    a = GM3.triangle_adjacency(graph)
    ids = np.asarray(np.load(ROOT.joinpath(*GCM.ITEMS_REL)), dtype=np.int64)
    _, _, blocks = KM._edge_block_distances(a, cal)
    sig = np.array([np.quantile(blocks[:, k], .5) for k in range(blocks.shape[1])])
    km, alpha, z = v14_kernel(blocks, sig, cal["curvatures"], cal["gain"],
                              np.linalg.norm(cal["curvatures"]))
    arr = build(ZDM, a, ids, km)
    ref = np.load(ROOT / "results/research/issue796/graphm3_geokernel_v13_coords.npz")
    v = np.asarray(ref["valid"], bool) & np.asarray(arr["valid"], bool)
    out["arms"]["graphm3"] = {
        "alpha": alpha, "gain": cal["gain"], "curvatures": cal["curvatures"].tolist(),
        "kernel_v14": stats(km),
        "kernel_v13": stats(KM.kernel_value(blocks, sig, cal["curvatures"], cal["gain"])),
        "procrustes_v14_vs_v13": procrustes(
            np.asarray(ref["coords"], float)[v], np.asarray(arr["coords"], float)[v]),
        "shared_valid": int(v.sum()),
    }
    sys.path.pop(0)

    # ---------------- graphm4: informational, same formula ----------------
    clean("TIGER_2018_graphm4_geokernel_v11_rq")
    import geokernel_v11_m4 as K4  # noqa: E402
    import graphm4 as GM4  # noqa: E402
    import graphcoord as GC4  # noqa: E402
    import zero_diag as ZD4  # noqa: E402
    cal = K4.load_calibration()
    graph = GC4.load_adjacency(ROOT.joinpath(*GC4.GRAPH_REL))
    a = GM4.square_motif_adjacency(graph)
    ids = np.asarray(np.load(ROOT.joinpath(*GC4.ITEMS_REL)), dtype=np.int64)
    _, _, blocks = K4._edge_block_distances(a, cal)
    sig = np.array([np.quantile(blocks[:, k], .5) for k in range(blocks.shape[1])])
    k4, alpha, z = v14_kernel(blocks, sig, cal["curvatures"], cal["gain"],
                              np.linalg.norm(cal["curvatures"]))
    arr = build(ZD4, a, ids, k4)
    ref = np.load(ROOT / "results/research/issue787/graphm4_geokernel_v11_coords.npz")
    v = np.asarray(ref["valid"], bool) & np.asarray(arr["valid"], bool)
    out["arms"]["graphm4"] = {
        "alpha": alpha, "gain": cal["gain"], "curvatures": cal["curvatures"].tolist(),
        "kernel_v14": stats(k4),
        "kernel_v11": stats(K4.kernel_value(blocks, sig, cal["curvatures"], cal["gain"])),
        "procrustes_v14_vs_v11": procrustes(
            np.asarray(ref["coords"], float)[v], np.asarray(arr["coords"], float)[v]),
        "shared_valid": int(v.sum()),
    }
    sys.path.pop(0)

    # ---------------- graphrecip: the fix ----------------
    sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v14_rq"))
    import geokernel_v14_recip as KR  # noqa: E402
    import graphrecip as GR  # noqa: E402
    import graphcoord as GCR  # noqa: E402
    import zero_diag as ZDR  # noqa: E402
    cal = KR.load_calibration()
    forward = GR.load_forward(ROOT.joinpath(*GR.FORWARD_REL))
    a = GR.reciprocal_adjacency(forward)
    ids = np.asarray(np.load(ROOT.joinpath(*GCR.ITEMS_REL)), dtype=np.int64)
    _, _, blocks = KR._edge_block_distances(a, cal)
    sig = np.array([np.quantile(blocks[:, k], .5) for k in range(blocks.shape[1])])
    kr = KR.kernel_value(blocks, sig, cal["curvatures"], cal["gain"])
    arr = build(ZDR, a, ids, kr)
    wadj = sparse.csr_matrix(a).astype(np.float64).copy()
    wadj.data = np.asarray(wadj.data, np.float64) * kr
    wadj.setdiag(0.0); wadj.eliminate_zeros()
    wadj = ((wadj + wadj.T) * 0.5).tocsr(); wadj.eliminate_zeros()
    _, gr, _ = ZDR.zero_diag_diffusion_matrix(wadj)
    ref13 = np.load(ROOT / "results/research/issue799/graphrecip_geokernel_v13_coords.npz")
    v13v = np.asarray(ref13["valid"], bool) & np.asarray(arr["valid"], bool)
    ref9 = np.load(ROOT / "results/research/issue770/graphrecip_geokernel_v9_coords.npz")
    v9v = np.asarray(ref9["valid"], bool) & np.asarray(arr["valid"], bool)
    out["arms"]["graphrecip"] = {
        "alpha": KR.asymmetry(cal["curvatures"]), "gain": cal["gain"],
        "curvatures": cal["curvatures"].tolist(),
        "calibration_sha256": cal["sha256"], "calibration_content_digest": cal["content_digest"],
        "motif_edges": int(a.nnz),
        "kernel_v14": stats(kr),
        "kernel_v13": stats(v13_kernel(blocks, sig, cal["curvatures"], cal["gain"],
                                       np.linalg.norm(cal["curvatures"]))),
        "procrustes_v14_vs_v13": procrustes(
            np.asarray(ref13["coords"], float)[v13v], np.asarray(arr["coords"], float)[v13v]),
        "procrustes_v14_vs_v9": procrustes(
            np.asarray(ref9["coords"], float)[v9v], np.asarray(arr["coords"], float)[v9v]),
        "spectrum_v14": spectrum(gr),
        "shared_valid_vs_v13": int(v13v.sum()),
    }

    (ROOT / "results/research/issue802/DIAGNOSIS.json").write_text(json.dumps(out, indent=2) + "\n")
    for arm, row in out["arms"].items():
        print(arm, "alpha=%.6f gain=%.6f" % (row["alpha"], row["gain"]))
        k = row["kernel_v14"]
        print("  v14 min/q25/q50/q75/max mean/std/enh %.4f/%.4f/%.4f/%.4f/%.4f %.4f/%.4f/%.3f" % (
            k["min"], k["q25"], k["q50"], k["q75"], k["max"], k["mean"], k["std"],
            k["enhanced_share"]))
        key = "procrustes_v14_vs_v11" if "procrustes_v14_vs_v11" in row else "procrustes_v14_vs_v13"
        print("  ", key, row[key])


if __name__ == "__main__":
    main()
