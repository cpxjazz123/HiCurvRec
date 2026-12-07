"""Issue #823 design probe: candidate low-end limiters for the balanced branch.

Builds the m3 / m4 / directed-ffl targets under each candidate map and reports the
RANK=32 Procrustes residual against the frozen references, so the v19 mechanism is
chosen from measurements, not intuition. Wedge (alpha=1) and recip (gate~1) are
formula-level invariant: the balanced branch weight there is ~0.

Candidates for the negative-side cap ``cap_neg`` in
``f_neg = -cap_neg |u| / (cap_neg + |u|)`` (positive side keeps ``cap = WEDGE_GAIN_REF/g``):
    v18  : cap_neg = cap          (current behaviour, sanity check)
    half : cap_neg = cap / 2
    sqrt : cap_neg = sqrt(cap)
    pow25: cap_neg = cap ** 0.25
    unit : cap_neg = 1            (v9 tanh depth)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy import stats as sstats

ROOT = Path(__file__).resolve().parents[3]
AREF = 0.14184212840073654
WEDGE_GAIN = 0.40509366091111926
AFFINE_INTERCEPT = -0.2781295756934051
AFFINE_SLOPE = 0.26995379986688933
ENVELOPE_LO = -4.513937995365573
ENVELOPE_HI = 0.505098691380538
ABS_WEIGHT, NORM_WEIGHT, LOCAL_WEIGHT = 2.0, 0.5, 0.2
MODES = ("v18", "tanh", "blend_g", "blend_cv", "blend_g2")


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


def gate(rho):
    return float(1.0 - np.exp(-max(float(rho) - 1.0, 0.0) ** 2))


def alpha_gaussian(rho):
    return float(np.clip(rho * np.exp(-(rho - 1.0) ** 2), 0.0, 1.0))


def neg_cap(cap, mode):
    if mode == "v18":
        return cap
    raise ValueError(mode)


def amplitude_v19(z, curvatures, gain, mode):
    c = np.asarray(curvatures, dtype=np.float64)
    neg = float(np.clip(-c, 0, None).sum() / np.abs(c).sum())
    rho = neg / AREF
    g = gate(rho)
    alpha = alpha_gaussian(rho)
    zb = z - float(np.median(z))
    rs = max(float((np.quantile(zb, .75) - np.quantile(zb, .25)) / 1.349), 1e-6)
    u = zb / rs
    cap = WEDGE_GAIN / gain
    f_bal = cap * u / (cap + np.abs(u) + 1e-30)
    if mode == "tanh":
        f_bal = np.tanh(z)
    elif mode == "blend_g":
        beta = max(0.0, min(1.0, gain))
        f_bal = (1 - beta) * f_bal + beta * np.tanh(z)
    elif mode == "blend_g2":
        beta = max(0.0, min(1.0, gain * gain))
        f_bal = (1 - beta) * f_bal + beta * np.tanh(z)
    elif mode == "blend_cv":
        scale = float(np.std(c) / (np.mean(c) + 1e-30))
        beta = max(0.0, min(1.0, scale))
        f_bal = (1 - beta) * f_bal + beta * np.tanh(z)
    amp_bal = (1 - g) * f_bal + g * np.tanh(z)
    m_asym = np.clip(AFFINE_INTERCEPT + AFFINE_SLOPE * z, ENVELOPE_LO, ENVELOPE_HI)
    return (1 - alpha) * amp_bal + alpha * m_asym


def kernel(blocks, sigmas, curvatures, gain, c_ref_norm, mode, norm="constant"):
    c = np.asarray(curvatures, dtype=np.float64)
    b = np.asarray(blocks, dtype=np.float64)
    s = np.asarray(sigmas, dtype=np.float64)
    neg = float(np.clip(-c, 0, None).sum() / np.abs(c).sum())
    rho = neg / AREF
    g = gate(rho)
    alpha = alpha_gaussian(rho)
    abs_w = ABS_WEIGHT * (1.0 - g)
    lw = LOCAL_WEIGHT + (1.0 - LOCAL_WEIGHT) * g
    norm_w = NORM_WEIGHT
    r = (b / s.reshape(1, -1)) ** 2
    d = np.sqrt((b * b).sum(axis=1) + 1e-12)
    scale = (1 - alpha) * float(np.quantile(d, .5)) + alpha * float(np.quantile(d, .25))
    z = (abs_w * (1 - (d / (scale + 1e-12)) ** 2) + norm_w * (1 - r.mean(axis=1))
         + lw * ((c / np.abs(c).sum()).reshape(1, -1) * (1 - r)).sum(axis=1))
    m = amplitude_v19(z, c, gain, mode)
    g_eff = gain * float(np.clip(np.linalg.norm(c) / c_ref_norm, 0.0, 1.0))
    return np.exp(np.clip(g_eff * m, -50, 50))


def build_undirected(ZD, adjacency, ids, weights):
    out = sparse.csr_matrix(adjacency).astype(np.float64).copy()
    out.data = np.asarray(out.data, dtype=np.float64) * weights
    out.setdiag(0.0)
    out.eliminate_zeros()
    out = ((out + out.T) * 0.5).tocsr()
    out.eliminate_zeros()
    arrays, diag = ZD.build_arrays(out, ids, seed=42, rank=32)
    return arrays


def build_directed(GC, w, ids, weights):
    out = sparse.csr_matrix(w).astype(np.float64).copy()
    out.data = np.asarray(out.data, dtype=np.float64) * weights
    out.setdiag(0.0)
    out.eliminate_zeros()
    degree = np.asarray(out.sum(axis=1)).ravel()
    valid = degree > 0
    inv = np.zeros_like(degree)
    inv[valid] = 1.0 / np.sqrt(degree[valid])
    scale = sparse.diags(inv, format="csr")
    s = (scale @ out).tocsr()
    g = (s + 0.5 * (s @ s)).tocsr()
    g.setdiag(0.0)
    g.eliminate_zeros()
    raw = GC.truncated_svd(g, rank=32, seed=42).astype(np.float64)
    coords, mu, sd = GC.standardize(raw, valid)
    return {"raw": raw, "coords": coords, "valid": valid}


def clean():
    for mod in ("geokernel_v11_wedge", "geokernel_v13_m3", "geokernel_v11_m4",
                "graphcoord", "graphwedge", "graphm3", "graphm4", "zero_diag",
                "curvdiff_m3", "curvdiff_m4", "curvdiff_mixed", "graphrecip", "graphffl"):
        sys.modules.pop(mod, None)


def main() -> None:
    out = {"schema": "genrec.issue823.probe/1", "modes": list(MODES), "arms": {}}

    # ---------------- graphm3 ----------------
    sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v13_rq"))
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
    ref = np.load(ROOT / "results/research/issue796/graphm3_geokernel_v13_coords.npz")
    ref_field = KM.kernel_value(blocks, sig, cal["curvatures"], cal["gain"])
    row = {"gain": cal["gain"], "mode": {}}
    for mode in MODES:
        k = kernel(blocks, sig, cal["curvatures"], cal["gain"],
                   np.linalg.norm(cal["curvatures"]), mode)
        arr = build_undirected(ZDM, a, ids, k)
        v = np.asarray(ref["valid"], bool) & np.asarray(arr["valid"], bool)
        row["mode"][mode] = {
            "kernel": stats(k),
            "field_pearson_vs_v13": float(np.corrcoef(k, ref_field)[0, 1]),
            "field_spearman_vs_v13": float(sstats.spearmanr(k, ref_field).correlation),
            "procrustes_vs_v13": procrustes(np.asarray(ref["coords"], float)[v],
                                            np.asarray(arr["coords"], float)[v]),
            "shared_valid": int(v.sum()),
        }
    out["arms"]["graphm3"] = row
    sys.path.pop(0)
    clean()

    # ---------------- graphm4 ----------------
    sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v11_rq"))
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
    ref = np.load(ROOT / "results/research/issue787/graphm4_geokernel_v11_coords.npz")
    ref_field = K4.kernel_value(blocks, sig, cal["curvatures"], cal["gain"])
    row = {"gain": cal["gain"], "mode": {}}
    for mode in MODES:
        k = kernel(blocks, sig, cal["curvatures"], cal["gain"],
                   np.linalg.norm(cal["curvatures"]), mode)
        arr = build_undirected(ZD4, a, ids, k)
        v = np.asarray(ref["valid"], bool) & np.asarray(arr["valid"], bool)
        row["mode"][mode] = {
            "kernel": stats(k),
            "field_pearson_vs_v11": float(np.corrcoef(k, ref_field)[0, 1]),
            "field_spearman_vs_v11": float(sstats.spearmanr(k, ref_field).correlation),
            "procrustes_vs_v11": procrustes(np.asarray(ref["coords"], float)[v],
                                            np.asarray(arr["coords"], float)[v]),
            "shared_valid": int(v.sum()),
        }
    out["arms"]["graphm4"] = row
    sys.path.pop(0)
    clean()

    # ---------------- graphffl (directed) ----------------
    sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v18_rq"))
    import geokernel_v18_ffl as KF  # noqa: E402
    import graphffl as GF  # noqa: E402
    import graphcoord as GCF  # noqa: E402
    cal = KF.load_calibration()
    forward = GF.load_forward(ROOT.joinpath(*GF.FORWARD_REL))
    _, w = GF.ffl_adjacency(forward)
    ids = np.asarray(np.load(ROOT.joinpath(*GCF.ITEMS_REL)), dtype=np.int64)
    _, _, blocks = KF._directed_edge_distances(w, cal)
    sig = np.array([np.quantile(blocks[:, k], .5) for k in range(blocks.shape[1])])
    ref18 = np.load(ROOT / "results/research/issue820/graphffl_geokernel_v18_coords.npz")
    ref9 = np.load(ROOT / "results/research/issue773/graphffl_geokernel_coords.npz")
    # v9 reference field (same inline construction as issue 822 diagnosis)
    b = blocks; s = sig; c = np.asarray(cal["curvatures"], float); gain = cal["gain"]
    r = (b / s.reshape(1, -1)) ** 2
    s_global = 1.0 - r.mean(axis=1)
    wv = c / (np.abs(c).sum() + 1e-30)
    s_local = (wv.reshape(1, -1) * (1.0 - r)).sum(axis=1)
    k_field_v9 = np.exp(np.clip(gain * np.tanh(0.5 * s_global + s_local), -50, 50))
    ref18_field = KF.kernel_value(blocks, sig, cal["curvatures"], cal["gain"])
    row = {"gain": cal["gain"], "mode": {}}
    for mode in MODES:
        k = kernel(blocks, sig, cal["curvatures"], cal["gain"],
                   np.linalg.norm(cal["curvatures"]), mode)
        arr = build_directed(GCF, w, ids, k)
        v18 = np.asarray(ref18["valid"], bool) & np.asarray(arr["valid"], bool)
        v9 = np.asarray(ref9["valid"], bool) & np.asarray(arr["valid"], bool)
        row["mode"][mode] = {
            "kernel": stats(k),
            "field_pearson_vs_v18": float(np.corrcoef(k, ref18_field)[0, 1]),
            "field_pearson_vs_v9": float(np.corrcoef(k, k_field_v9)[0, 1]),
            "field_spearman_vs_v9": float(sstats.spearmanr(k, k_field_v9).correlation),
            "procrustes_vs_v18_822": procrustes(np.asarray(ref18["coords"], float)[v18],
                                                np.asarray(arr["coords"], float)[v18]),
            "procrustes_vs_v9_774": procrustes(np.asarray(ref9["coords"], float)[v9],
                                               np.asarray(arr["coords"], float)[v9]),
            "shared_valid": int(v18.sum()),
        }
    out["arms"]["graphffl"] = row
    sys.path.pop(0)
    clean()

    path = ROOT / "results/research/issue823/PROBE_B.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    for arm, row in out["arms"].items():
        print(arm, "gain", round(row["gain"], 6))
        for mode, m in row["mode"].items():
            k = m["kernel"]
            proc = m.get("procrustes_vs_v13", m.get("procrustes_vs_v11", m.get("procrustes_vs_v9_774")))
            print("  %-5s K[%.3f,%.3f] mean %.3f enh %.3f  proc %s %.4f" % (
                mode, k["min"], k["max"], k["mean"], k["enhanced_share"],
                "vs_ref", proc["residual_frobenius"]))


if __name__ == "__main__":
    main()
