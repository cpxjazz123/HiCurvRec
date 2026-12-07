"""Issue #823 diagnosis: v19 asymmetric balanced branch across the five motifs.

Builds each motif's target under the v19 kernel and reports the RANK=32 Procrustes
residual against its frozen reference; for graphffl it also compares v19 vs v18 (#822)
and vs #774 v9 at the kernel-field and target level.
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


ANISOTROPY_POWER = 2.0


def anisotropy(curvatures):
    c = np.abs(np.asarray(curvatures, dtype=np.float64))
    mean = float(c.mean())
    return 0.0 if mean <= 0.0 else float(c.std() / mean)


def balanced_blend(curvatures):
    return float(np.clip(anisotropy(curvatures) ** ANISOTROPY_POWER, 0.0, 1.0))


def amplitude_v19(z, curvatures, gain, cap_mode="v19"):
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
    beta = 0.0 if cap_mode == "v18" else balanced_blend(c)
    f_blend = (1 - beta) * f_bal + beta * np.tanh(z)
    amp_bal = (1 - g) * f_blend + g * np.tanh(z)
    m_asym = np.clip(AFFINE_INTERCEPT + AFFINE_SLOPE * z, ENVELOPE_LO, ENVELOPE_HI)
    return (1 - alpha) * amp_bal + alpha * m_asym


def kernel(blocks, sigmas, curvatures, gain, c_ref_norm, cap_mode="v19"):
    c = np.asarray(curvatures, dtype=np.float64)
    b = np.asarray(blocks, dtype=np.float64)
    s = np.asarray(sigmas, dtype=np.float64)
    neg = float(np.clip(-c, 0, None).sum() / np.abs(c).sum())
    rho = neg / AREF
    g = gate(rho)
    alpha = alpha_gaussian(rho)
    abs_w = ABS_WEIGHT * (1.0 - g)
    lw = LOCAL_WEIGHT + (1.0 - LOCAL_WEIGHT) * g
    r = (b / s.reshape(1, -1)) ** 2
    d = np.sqrt((b * b).sum(axis=1) + 1e-12)
    scale = (1 - alpha) * float(np.quantile(d, .5)) + alpha * float(np.quantile(d, .25))
    z = (abs_w * (1 - (d / (scale + 1e-12)) ** 2) + NORM_WEIGHT * (1 - r.mean(axis=1))
         + lw * ((c / np.abs(c).sum()).reshape(1, -1) * (1 - r)).sum(axis=1))
    g_eff = gain * float(np.clip(np.linalg.norm(c) / c_ref_norm, 0.0, 1.0))
    return np.exp(np.clip(g_eff * amplitude_v19(z, c, gain, cap_mode), -50, 50))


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
                "geokernel_v18_recip", "geokernel_v18_ffl", "geokernel_v19_ffl",
                "graphcoord", "graphwedge", "graphm3", "graphm4", "graphrecip",
                "graphffl", "zero_diag", "curvdiff_m3", "curvdiff_m4",
                "curvdiff_mixed", "curvdiff_ffl"):
        sys.modules.pop(mod, None)


def v9_field(blocks, sigmas, curvatures, gain):
    b = np.asarray(blocks, float); s = np.asarray(sigmas, float)
    c = np.asarray(curvatures, float)
    r = (b / s.reshape(1, -1)) ** 2
    s_global = 1.0 - r.mean(axis=1)
    w = c / (np.abs(c).sum() + 1e-30)
    s_local = (w.reshape(1, -1) * (1.0 - r)).sum(axis=1)
    return np.exp(np.clip(float(gain) * np.tanh(0.5 * s_global + s_local), -50, 50))


def ffl_section():
    sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v19_rq"))
    import geokernel_v19_ffl as KF  # noqa: E402
    import graphffl as GF  # noqa: E402
    import graphcoord as GCF  # noqa: E402
    cal = KF.load_calibration()
    forward = GF.load_forward(ROOT.joinpath(*GF.FORWARD_REL))
    _, w = GF.ffl_adjacency(forward)
    ids = np.asarray(np.load(ROOT.joinpath(*GCF.ITEMS_REL)), dtype=np.int64)
    _, _, blocks = KF._directed_edge_distances(w, cal)
    sig = np.array([np.quantile(blocks[:, k], .5) for k in range(blocks.shape[1])])
    c = np.asarray(cal["curvatures"], float)
    gain = cal["gain"]
    k19 = KF.kernel_value(blocks, sig, c, gain)
    k19_inline = kernel(blocks, sig, c, gain, np.linalg.norm(c), "v19")
    assert np.allclose(k19, k19_inline, rtol=0, atol=1e-12)
    k18 = kernel(blocks, sig, c, gain, np.linalg.norm(c), "v18")
    kv9 = v9_field(blocks, sig, c, gain)
    identity = KF.load_identity()
    t19 = np.load(identity["target_path"])
    t18 = np.load(ROOT / "results/research/issue820/graphffl_geokernel_v18_coords.npz")
    t9 = np.load(ROOT / "results/research/issue773/graphffl_geokernel_coords.npz")
    valid19 = np.asarray(t19["valid"], bool)
    v18 = valid19 & np.asarray(t18["valid"], bool)
    v9 = valid19 & np.asarray(t9["valid"], bool)
    row = {
        "gain": gain, "directed": True,
        "calibration_sha256": cal["sha256"],
        "kernel_v19": stats(k19), "kernel_v18": stats(k18), "kernel_v9": stats(kv9),
        "field_pearson_v19_vs_v18": float(np.corrcoef(k19, k18)[0, 1]),
        "field_pearson_v19_vs_v9": float(np.corrcoef(k19, kv9)[0, 1]),
        "field_spearman_v19_vs_v9": float(sstats.spearmanr(k19, kv9).correlation),
        "field_max_abs_v19_vs_v9": float(np.max(np.abs(k19 - kv9))),
        "k_min_v19_minus_v9": float(stats(k19)["min"] - stats(kv9)["min"]),
        "k_min_v18_minus_v9": float(stats(k18)["min"] - stats(kv9)["min"]),
        "procrustes_v19_vs_v18_822": procrustes(np.asarray(t18["coords"], float)[v18],
                                                np.asarray(t19["coords"], float)[v18]),
        "procrustes_v19_vs_v9_774": procrustes(np.asarray(t9["coords"], float)[v9],
                                               np.asarray(t19["coords"], float)[v9]),
        "procrustes_v18_vs_v9_774": procrustes(np.asarray(t9["coords"], float)[v9],
                                               np.asarray(t18["coords"], float)[v9]),
        "shared_valid_vs_v18": int(v18.sum()), "shared_valid_vs_v9": int(v9.sum()),
        "target": {"path": identity["target_path"], "sha256": identity["target_sha256"],
                   "content_digest": identity["target_digest"], "valid": identity["valid"]},
        "balanced_blend_rule": KF.balanced_blend(cal["curvatures"]), "anisotropy": KF.anisotropy(cal["curvatures"]),
    }
    sys.path.pop(0)
    clean()
    return row


def undirected_arm(name, tree, kname, graph_module, adj_attr, ref_target, ref_prefix, ref_kernel_mod):
    sys.path.insert(0, str(ROOT / "stage2_RQ-VAE" / tree))
    Kmod = __import__(kname)
    G = __import__(graph_module)
    GC = __import__("graphcoord")
    ZD = __import__("zero_diag")
    cal = Kmod.load_calibration()
    ids = np.asarray(np.load(ROOT.joinpath(*GC.ITEMS_REL)), dtype=np.int64)
    if name == "graphwedge":
        graph = G.load_undirected(ROOT.joinpath(*G.GRAPH_REL))
        a = G.motif_matrix(graph)[0]
    elif name == "graphm3":
        graph = GC.load_adjacency(ROOT.joinpath(*GC.GRAPH_REL))
        a = G.triangle_adjacency(graph)
    else:
        graph = GC.load_adjacency(ROOT.joinpath(*GC.GRAPH_REL))
        a = G.square_motif_adjacency(graph)
    _, _, blocks = Kmod._edge_block_distances(a, cal)
    sig = np.array([np.quantile(blocks[:, k], .5) for k in range(blocks.shape[1])])
    k19 = kernel(blocks, sig, cal["curvatures"], cal["gain"],
                 np.linalg.norm(cal["curvatures"]), "v19")
    arr = build_undirected(ZD, a, ids, k19)
    ref = np.load(ROOT / ref_target)
    ref_field = Kmod.kernel_value(blocks, sig, cal["curvatures"], cal["gain"])
    v = np.asarray(ref["valid"], bool) & np.asarray(arr["valid"], bool)
    row = {
        "gain": cal["gain"],
        "kernel_v19": stats(k19), "kernel_" + ref_prefix: stats(ref_field),
        "field_pearson": float(np.corrcoef(k19, ref_field)[0, 1]),
        "field_spearman": float(sstats.spearmanr(k19, ref_field).correlation),
        "procrustes": procrustes(np.asarray(ref["coords"], float)[v],
                                 np.asarray(arr["coords"], float)[v]),
        "shared_valid": int(v.sum()),
    }
    sys.path.pop(0)
    clean()
    return row


def main():
    out = {"schema": "genrec.issue823.diagnosis/1", "issue": 823,
           "arm": "TIGER_2018_graphffl_geokernel_v19_rq",
           "choice": "ANISOTROPY_BLEND_FRONTIER",
           "balanced_blend_rule": "clip((std(|c|)/mean(|c|))^2,0,1) on tanh(z)",
           "arms": {}}
    out["arms"]["graphwedge"] = undirected_arm(
        "graphwedge", "TIGER_2018_graphwedge_geokernel_v11_rq", "geokernel_v11_wedge",
        "graphwedge", "motif_matrix", "results/research/issue785/graphwedge_geokernel_v11_coords.npz",
        "v11", "geokernel_v11_wedge")
    out["arms"]["graphm3"] = undirected_arm(
        "graphm3", "TIGER_2018_graphm3_geokernel_v13_rq", "geokernel_v13_m3",
        "graphm3", "triangle_adjacency", "results/research/issue796/graphm3_geokernel_v13_coords.npz",
        "v13", "geokernel_v13_m3")
    out["arms"]["graphm4"] = undirected_arm(
        "graphm4", "TIGER_2018_graphm4_geokernel_v11_rq", "geokernel_v11_m4",
        "graphm4", "square_motif_adjacency", "results/research/issue787/graphm4_geokernel_v11_coords.npz",
        "v11", "geokernel_v11_m4")

    # graphrecip: constant 0.5 s_global, gate~1, alpha~0; v19 must stay at v18.
    sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v18_rq"))
    import geokernel_v18_recip as KR  # noqa: E402
    import graphrecip as GR  # noqa: E402
    import graphcoord as GCR  # noqa: E402
    import zero_diag as ZDR  # noqa: E402
    cal = KR.load_calibration()
    forward = GR.load_forward(ROOT.joinpath(*GR.FORWARD_REL))
    a = GR.reciprocal_adjacency(forward)
    ids = np.asarray(np.load(ROOT.joinpath(*GCR.ITEMS_REL)), dtype=np.int64)
    _, _, blocks = KR._edge_block_distances(a, cal)
    sig = np.array([np.quantile(blocks[:, k], .5) for k in range(blocks.shape[1])])
    k19 = kernel(blocks, sig, cal["curvatures"], cal["gain"],
                 np.linalg.norm(cal["curvatures"]), "v19")
    kv18 = KR.kernel_value(blocks, sig, cal["curvatures"], cal["gain"])
    ref = np.load(ROOT / "results/research/issue815/graphrecip_geokernel_v18_coords.npz")
    arr = build_undirected(ZDR, a, ids, k19)
    v = np.asarray(ref["valid"], bool) & np.asarray(arr["valid"], bool)
    out["arms"]["graphrecip"] = {
        "gain": cal["gain"],
        "kernel_v19": stats(k19), "kernel_v18": stats(kv18),
        "field_pearson_v19_vs_v18": float(np.corrcoef(k19, kv18)[0, 1]),
        "field_spearman_v19_vs_v18": float(sstats.spearmanr(k19, kv18).correlation),
        "field_max_abs_v19_vs_v18": float(np.max(np.abs(k19 - kv18))),
        "procrustes_v19_vs_v18_818": procrustes(np.asarray(ref["coords"], float)[v],
                                                np.asarray(arr["coords"], float)[v]),
        "shared_valid": int(v.sum()),
    }
    sys.path.pop(0)
    clean()

    out["arms"]["graphffl"] = ffl_section()
    path = ROOT / "results/research/issue823/DIAGNOSIS.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    for arm, row in out["arms"].items():
        k = row["kernel_v19"]
        proc = row.get("procrustes", row.get("procrustes_v19_vs_v18_818",
                                            row.get("procrustes_v19_vs_v18_822")))
        print("%-10s K[%.4f,%.4f] mean %.4f enh %.3f proc %.4f" % (
            arm, k["min"], k["max"], k["mean"], k["enhanced_share"],
            proc["residual_frobenius"]))
    ffl = out["arms"]["graphffl"]
    print("ffl: v19-v9 proc %.4f (v18-v9 %.4f), Kmin v19/v18/v9 %.4f/%.4f/%.4f" % (
        ffl["procrustes_v19_vs_v9_774"]["residual_frobenius"],
        ffl["procrustes_v18_vs_v9_774"]["residual_frobenius"],
        ffl["kernel_v19"]["min"], ffl["kernel_v18"]["min"], ffl["kernel_v9"]["min"]))


if __name__ == "__main__":
    main()
