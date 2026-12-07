"""Issue #826 design probe: curvature-anisotropy score-composition transition for v20.

Candidate gates ``w(a)`` switch the score from the v18 composition
``2.0 s_abs + 0.5 s_global + 0.2 s_local`` to the v9 composition
``0.5 s_global + 1.0 s_local`` and the balanced amplitude from ``f_bal`` to ``tanh``.
Builds each motif target and measures the RANK=32 Procrustes vs the frozen reference.

Modes:
    v18   : w = 0 everywhere (sanity check)
    lin   : w = clip((a - 0.16) / 0.13, 0, 1)
    mid   : w = clip((a - 0.25) / 0.05, 0, 1)
    sharp : w = clip((a - 0.265) / 0.02, 0, 1)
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
MODES = ("v18", "lin", "mid", "sharp")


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


def anisotropy(curvatures):
    c = np.abs(np.asarray(curvatures, dtype=np.float64))
    mean = float(c.mean())
    return 0.0 if mean <= 0.0 else float(c.std() / mean)


def transition(a, mode):
    if mode == "v18":
        return 0.0
    if mode == "lin":
        return float(np.clip((a - 0.16) / 0.13, 0.0, 1.0))
    if mode == "mid":
        return float(np.clip((a - 0.25) / 0.05, 0.0, 1.0))
    if mode == "sharp":
        return float(np.clip((a - 0.265) / 0.02, 0.0, 1.0))
    raise ValueError(mode)


def amplitude_v20(z, curvatures, gain, w):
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
    f_blend = (1.0 - w) * f_bal + w * np.tanh(z)
    amp_bal = (1.0 - g) * f_blend + g * np.tanh(z)
    m_asym = np.clip(AFFINE_INTERCEPT + AFFINE_SLOPE * z, ENVELOPE_LO, ENVELOPE_HI)
    return (1.0 - alpha) * amp_bal + alpha * m_asym


def kernel(blocks, sigmas, curvatures, gain, c_ref_norm, mode):
    c = np.asarray(curvatures, dtype=np.float64)
    b = np.asarray(blocks, dtype=np.float64)
    s = np.asarray(sigmas, dtype=np.float64)
    a = anisotropy(c)
    w = transition(a, mode)
    neg = float(np.clip(-c, 0, None).sum() / np.abs(c).sum())
    rho = neg / AREF
    g = gate(rho)
    alpha = alpha_gaussian(rho)
    abs_w = ABS_WEIGHT * (1.0 - g) * (1.0 - w)
    lw = (1.0 - w) * (LOCAL_WEIGHT + (1.0 - LOCAL_WEIGHT) * g) + w * 1.0
    r = (b / s.reshape(1, -1)) ** 2
    d = np.sqrt((b * b).sum(axis=1) + 1e-12)
    scale = (1 - alpha) * float(np.quantile(d, .5)) + alpha * float(np.quantile(d, .25))
    z = (abs_w * (1 - (d / (scale + 1e-12)) ** 2) + NORM_WEIGHT * (1 - r.mean(axis=1))
         + lw * ((c / np.abs(c).sum()).reshape(1, -1) * (1 - r)).sum(axis=1))
    m = amplitude_v20(z, c, gain, w)
    g_eff = gain * float(np.clip(np.linalg.norm(c) / c_ref_norm, 0.0, 1.0))
    return np.exp(np.clip(g_eff * m, -50, 50)), w


def build_undirected(ZD, adjacency, ids, weights):
    out = sparse.csr_matrix(adjacency).astype(np.float64).copy()
    out.data = np.asarray(out.data, dtype=np.float64) * weights
    out.setdiag(0.0)
    out.eliminate_zeros()
    out = ((out + out.T) * 0.5).tocsr()
    out.eliminate_zeros()
    arrays, diag = ZD.build_arrays(out, ids, seed=42, rank=32)
    return arrays


def clean():
    for mod in ("geokernel_v11_wedge", "geokernel_v13_m3", "geokernel_v11_m4",
                "geokernel_v18_ffl", "geokernel_v19_ffl", "geokernel_v20_ffl",
                "graphcoord", "graphwedge", "graphm3", "graphm4", "graphrecip",
                "graphffl", "zero_diag", "curvdiff_m3", "curvdiff_m4",
                "curvdiff_mixed", "curvdiff_ffl"):
        sys.modules.pop(mod, None)


def main() -> None:
    out = {"schema": "genrec.issue826.probe/1", "modes": list(MODES), "arms": {}}

    # ---------------- graphwedge ----------------
    sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v11_rq"))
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
    ref = np.load(ROOT / "results/research/issue785/graphwedge_geokernel_v11_coords.npz")
    row = {"gain": cal["gain"], "anisotropy": anisotropy(cal["curvatures"]), "mode": {}}
    for mode in MODES:
        k, w = kernel(blocks, sig, cal["curvatures"], cal["gain"],
                      np.linalg.norm(cal["curvatures"]), mode)
        arr = build_undirected(ZDW, a, ids, k)
        v = np.asarray(ref["valid"], bool) & np.asarray(arr["valid"], bool)
        row["mode"][mode] = {"w": w, "kernel": stats(k),
                             "procrustes": procrustes(np.asarray(ref["coords"], float)[v],
                                                      np.asarray(arr["coords"], float)[v]),
                             "shared_valid": int(v.sum())}
    out["arms"]["graphwedge"] = row
    sys.path.pop(0)
    clean()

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
    row = {"gain": cal["gain"], "anisotropy": anisotropy(cal["curvatures"]), "mode": {}}
    for mode in MODES:
        k, w = kernel(blocks, sig, cal["curvatures"], cal["gain"],
                      np.linalg.norm(cal["curvatures"]), mode)
        arr = build_undirected(ZDM, a, ids, k)
        v = np.asarray(ref["valid"], bool) & np.asarray(arr["valid"], bool)
        row["mode"][mode] = {"w": w, "kernel": stats(k),
                             "procrustes": procrustes(np.asarray(ref["coords"], float)[v],
                                                      np.asarray(arr["coords"], float)[v]),
                             "shared_valid": int(v.sum())}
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
    row = {"gain": cal["gain"], "anisotropy": anisotropy(cal["curvatures"]), "mode": {}}
    for mode in MODES:
        k, w = kernel(blocks, sig, cal["curvatures"], cal["gain"],
                      np.linalg.norm(cal["curvatures"]), mode)
        arr = build_undirected(ZD4, a, ids, k)
        v = np.asarray(ref["valid"], bool) & np.asarray(arr["valid"], bool)
        row["mode"][mode] = {"w": w, "kernel": stats(k),
                             "procrustes": procrustes(np.asarray(ref["coords"], float)[v],
                                                      np.asarray(arr["coords"], float)[v]),
                             "shared_valid": int(v.sum())}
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
    row = {"gain": cal["gain"], "anisotropy": anisotropy(cal["curvatures"]), "mode": {}}
    for mode in MODES:
        k, wsc = kernel(blocks, sig, cal["curvatures"], cal["gain"],
                        np.linalg.norm(cal["curvatures"]), mode)
        outw = sparse.csr_matrix(w).astype(np.float64).copy()
        outw.data = np.asarray(outw.data, np.float64) * k
        outw.setdiag(0.0)
        outw.eliminate_zeros()
        degree = np.asarray(outw.sum(axis=1)).ravel()
        valid = degree > 0
        inv = np.zeros_like(degree)
        inv[valid] = 1.0 / np.sqrt(degree[valid])
        scale = sparse.diags(inv, format="csr")
        s = (scale @ outw).tocsr()
        g = (s + 0.5 * (s @ s)).tocsr()
        g.setdiag(0.0)
        g.eliminate_zeros()
        raw = GCF.truncated_svd(g, rank=32, seed=42).astype(np.float64)
        coords, mu, sd = GCF.standardize(raw, valid)
        v18 = valid & np.asarray(ref18["valid"], bool)
        v9 = valid & np.asarray(ref9["valid"], bool)
        row["mode"][mode] = {
            "w": wsc, "kernel": stats(k),
            "procrustes_vs_v18_822": procrustes(np.asarray(ref18["coords"], float)[v18],
                                                coords[v18]),
            "procrustes_vs_v9_774": procrustes(np.asarray(ref9["coords"], float)[v9],
                                               coords[v9]),
            "shared_valid_vs_v18": int(v18.sum()), "shared_valid_vs_v9": int(v9.sum())}
    out["arms"]["graphffl"] = row
    sys.path.pop(0)
    clean()

    path = ROOT / "results/research/issue826/PROBE.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    for arm, row in out["arms"].items():
        print(arm, "a=%.6f gain=%.6f" % (row["anisotropy"], row["gain"]))
        for mode, m in row["mode"].items():
            k = m["kernel"]
            proc = m["procrustes"]["residual_frobenius"] if "procrustes" in m else \
                m["procrustes_vs_v9_774"]["residual_frobenius"]
            print("  %-5s w=%.3f K[%.3f,%.3f] mean %.3f  proc %.4f" % (
                mode, m["w"], k["min"], k["max"], k["mean"], proc))


if __name__ == "__main__":
    main()
