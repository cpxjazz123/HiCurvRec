"""Issue #810 diagnosis: v17 Gaussian regime weight and gated s_global across the four motifs.

Compares the v17 kernel with v16/v9/#729 on graphrecip and with the v11/v13 references on
graphwedge/graphm3/graphm4, and records the rejected ``norm_weight = 0.5`` control (which just
re-creates the v9 field).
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


def spectrum(g):
    from scipy.sparse.linalg import svds
    vals = svds(g.astype(np.float64), k=32, which="LM", v0=np.ones(g.shape[0]), tol=1e-10)[1]
    vals = np.sort(vals)[::-1]
    return {"top10": [float(x) for x in vals[:10]],
            "effective_rank": float(vals.sum() ** 2 / (vals ** 2).sum())}


def gate(rho):
    return float(1.0 - np.exp(-max(float(rho) - 1.0, 0.0) ** 2))


def alpha_gaussian(rho):
    return float(np.clip(rho * np.exp(-(rho - 1.0) ** 2), 0.0, 1.0))


def kernel(blocks, sigmas, curvatures, gain, c_ref_norm, *, norm="gated", alpha_rule="gaussian"):
    c = np.asarray(curvatures, dtype=np.float64)
    b = np.asarray(blocks, dtype=np.float64)
    s = np.asarray(sigmas, dtype=np.float64)
    neg = float(np.clip(-c, 0, None).sum() / np.abs(c).sum())
    rho = neg / AREF
    g = gate(rho)
    alpha = alpha_gaussian(rho) if alpha_rule == "gaussian" else float(np.clip(rho * np.exp(1.0 - rho), 0.0, 1.0))
    abs_w = ABS_WEIGHT * (1.0 - g)
    lw = LOCAL_WEIGHT + (1.0 - LOCAL_WEIGHT) * g
    norm_w = (NORM_WEIGHT * (1.0 - g)) if norm == "gated" else NORM_WEIGHT
    r = (b / s.reshape(1, -1)) ** 2
    d = np.sqrt((b * b).sum(axis=1) + 1e-12)
    scale = (1 - alpha) * float(np.quantile(d, .5)) + alpha * float(np.quantile(d, .25))
    z = (abs_w * (1 - (d / (scale + 1e-12)) ** 2) + norm_w * (1 - r.mean(axis=1))
         + lw * ((c / np.abs(c).sum()).reshape(1, -1) * (1 - r)).sum(axis=1))
    zb = z - float(np.median(z))
    rs = max(float((np.quantile(zb, .75) - np.quantile(zb, .25)) / 1.349), 1e-6)
    cap = WEDGE_GAIN / gain
    u = zb / rs
    f_bal = cap * u / (cap + np.abs(u))
    amp = (1 - g) * f_bal + g * np.tanh(z)
    m_asym = np.clip(AFFINE_INTERCEPT + AFFINE_SLOPE * z, ENVELOPE_LO, ENVELOPE_HI)
    m = (1 - alpha) * amp + alpha * m_asym
    g_eff = gain * float(np.clip(np.linalg.norm(c) / c_ref_norm, 0.0, 1.0))
    return np.exp(np.clip(g_eff * m, -50, 50)), alpha, rho, g, abs_w, lw, norm_w


def build(ZD, adjacency, ids, weights):
    out = sparse.csr_matrix(adjacency).astype(np.float64).copy()
    out.data = np.asarray(out.data, dtype=np.float64) * weights
    out.setdiag(0.0)
    out.eliminate_zeros()
    out = ((out + out.T) * 0.5).tocsr()
    out.eliminate_zeros()
    arrays, diag = ZD.build_arrays(out, ids, seed=42, rank=32)
    return arrays


def clean():
    for mod in ("geokernel_v11_wedge", "geokernel_v13_m3", "geokernel_v17_recip", "geokernel_v16_recip",
                "geokernel_v11_m4", "graphcoord", "graphwedge", "graphm3", "graphm4", "graphrecip",
                "curvdiff_m3", "curvdiff_mixed", "curvdiff_m4", "zero_diag"):
        sys.modules.pop(mod, None)


def main() -> None:
    out = {"schema": "genrec.issue810.diagnosis/1",
           "issue": 810, "arm": "TIGER_2018_graphrecip_geokernel_v17_rq",
           "choice": "GATED_NORM_WEIGHT",
           "constants": {"asymmetry_ref": AREF, "wedge_gain_ref": WEDGE_GAIN,
                         "abs_weight": ABS_WEIGHT, "local_weight": LOCAL_WEIGHT,
                         "norm_weight": NORM_WEIGHT,
                         "gate": "1-exp(-max(rho-1,0)^2)",
                         "asymmetry_rule": "rho*exp(-(rho-1)^2)",
                         "abs_weight_rule": "2*(1-gate)",
                         "norm_weight_rule": "0.5*(1-gate)",
                         "local_weight_rule": "0.2+0.8*gate",
                         "amplitude_rule": "(1-gate)*f_bal+gate*tanh(z)"},
           "arms": {}}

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
    kw, alpha, rho, g, abs_w, lw, nw = kernel(blocks, sig, cal["curvatures"], cal["gain"],
                                              np.linalg.norm(cal["curvatures"]))
    arr = build(ZDW, a, ids, kw)
    ref = np.load(ROOT / "results/research/issue785/graphwedge_geokernel_v11_coords.npz")
    v = np.asarray(ref["valid"], bool) & np.asarray(arr["valid"], bool)
    ref_kw = KW.kernel_value(blocks, sig, cal["curvatures"], cal["gain"])
    out["arms"]["graphwedge"] = {
        "alpha": alpha, "rho": rho, "gate": g, "gain": cal["gain"],
        "abs_weight_effective": abs_w, "norm_weight_effective": nw, "local_weight_effective": lw,
        "kernel_v17": stats(kw), "kernel_v11": stats(ref_kw),
        "field_pearson_v17_vs_v11": float(np.corrcoef(kw, ref_kw)[0, 1]),
        "field_spearman_v17_vs_v11": float(sstats.spearmanr(kw, ref_kw).correlation),
        "procrustes_v17_vs_v11": procrustes(
            np.asarray(ref["coords"], float)[v], np.asarray(arr["coords"], float)[v]),
        "shared_valid": int(v.sum())}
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
    km, alpha, rho, g, abs_w, lw, nw = kernel(blocks, sig, cal["curvatures"], cal["gain"],
                                              np.linalg.norm(cal["curvatures"]))
    arr = build(ZDM, a, ids, km)
    ref = np.load(ROOT / "results/research/issue796/graphm3_geokernel_v13_coords.npz")
    v = np.asarray(ref["valid"], bool) & np.asarray(arr["valid"], bool)
    ref_km = KM.kernel_value(blocks, sig, cal["curvatures"], cal["gain"])
    out["arms"]["graphm3"] = {
        "alpha": alpha, "rho": rho, "gate": g, "gain": cal["gain"],
        "abs_weight_effective": abs_w, "norm_weight_effective": nw, "local_weight_effective": lw,
        "kernel_v17": stats(km), "kernel_v13": stats(ref_km),
        "field_pearson_v17_vs_v13": float(np.corrcoef(km, ref_km)[0, 1]),
        "field_spearman_v17_vs_v13": float(sstats.spearmanr(km, ref_km).correlation),
        "procrustes_v17_vs_v13": procrustes(
            np.asarray(ref["coords"], float)[v], np.asarray(arr["coords"], float)[v]),
        "shared_valid": int(v.sum())}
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
    k4, alpha, rho, g, abs_w, lw, nw = kernel(blocks, sig, cal["curvatures"], cal["gain"],
                                              np.linalg.norm(cal["curvatures"]))
    arr = build(ZD4, a, ids, k4)
    ref = np.load(ROOT / "results/research/issue787/graphm4_geokernel_v11_coords.npz")
    v = np.asarray(ref["valid"], bool) & np.asarray(arr["valid"], bool)
    ref_k4 = K4.kernel_value(blocks, sig, cal["curvatures"], cal["gain"])
    out["arms"]["graphm4"] = {
        "alpha": alpha, "rho": rho, "gate": g, "gain": cal["gain"],
        "abs_weight_effective": abs_w, "norm_weight_effective": nw, "local_weight_effective": lw,
        "kernel_v17": stats(k4), "kernel_v11": stats(ref_k4),
        "field_pearson_v17_vs_v11": float(np.corrcoef(k4, ref_k4)[0, 1]),
        "field_spearman_v17_vs_v11": float(sstats.spearmanr(k4, ref_k4).correlation),
        "procrustes_v17_vs_v11": procrustes(
            np.asarray(ref["coords"], float)[v], np.asarray(arr["coords"], float)[v]),
        "shared_valid": int(v.sum())}
    sys.path.pop(0)
    clean()

    # ---------------- graphrecip ----------------
    sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v17_rq"))
    import geokernel_v17_recip as KR  # noqa: E402
    import graphrecip as GR  # noqa: E402
    import graphcoord as GCR  # noqa: E402
    import zero_diag as ZDR  # noqa: E402
    cal = KR.load_calibration()
    forward = GR.load_forward(ROOT.joinpath(*GR.FORWARD_REL))
    a = GR.reciprocal_adjacency(forward)
    ids = np.asarray(np.load(ROOT.joinpath(*GCR.ITEMS_REL)), dtype=np.int64)
    _, _, blocks = KR._edge_block_distances(a, cal)
    sig = np.array([np.quantile(blocks[:, k], .5) for k in range(blocks.shape[1])])
    kr, alpha, rho, g, abs_w, lw, nw = kernel(blocks, sig, cal["curvatures"], cal["gain"],
                                              np.linalg.norm(cal["curvatures"]))
    kv17 = KR.kernel_value(blocks, sig, cal["curvatures"], cal["gain"])
    assert np.allclose(kr, kv17, rtol=0, atol=1e-12)
    arr = build(ZDR, a, ids, kr)
    wadj = sparse.csr_matrix(a).astype(np.float64).copy()
    wadj.data = np.asarray(wadj.data, np.float64) * kr
    wadj.setdiag(0.0)
    wadj.eliminate_zeros()
    wadj = ((wadj + wadj.T) * 0.5).tocsr()
    wadj.eliminate_zeros()
    _, gr, _ = ZDR.zero_diag_diffusion_matrix(wadj)
    ref16 = np.load(ROOT / "results/research/issue808/graphrecip_geokernel_v16_coords.npz")
    ref15 = np.load(ROOT / "results/research/issue805/graphrecip_geokernel_v15_coords.npz")
    ref9 = np.load(ROOT / "results/research/issue770/graphrecip_geokernel_v9_coords.npz")
    ref729 = np.load(ROOT / "results/research/issue729/recip_unifiedcurv_coords.npz")
    v16v = np.asarray(ref16["valid"], bool) & np.asarray(arr["valid"], bool)
    v15v = np.asarray(ref15["valid"], bool) & np.asarray(arr["valid"], bool)
    v9v = np.asarray(ref9["valid"], bool) & np.asarray(arr["valid"], bool)
    v729v = np.asarray(ref729["valid"], bool) & np.asarray(arr["valid"], bool)
    sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v9_rq"))
    import geokernel_v9_recip as K9  # noqa: E402
    k9 = K9.kernel_value(blocks, sig, cal["curvatures"], cal["gain"])
    sys.path.pop(0)
    sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v16_rq"))
    import geokernel_v16_recip as K16  # noqa: E402
    k16 = K16.kernel_value(blocks, sig, cal["curvatures"], cal["gain"])
    sys.path.pop(0)
    sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_unifiedcurv_rq"))
    import unifiedkernel as UK  # noqa: E402
    ident729 = json.loads((ROOT / "results/research/issue729/recip_unifiedcurv_identity.json").read_text())
    _, _, dneg, dpos = UK._edge_subspace_distances(a, cal)
    k729 = UK.kernel_value(dneg, dpos, ident729["sigma_negative"], ident729["sigma_positive"],
                           ident729["gain"])
    sys.path.pop(0)
    for key in ("min", "max", "mean"):
        assert abs(stats(k729)[key] - ident729["kernel_" + key]) < 1e-9, key
    assert abs(stats(k729)["enhanced_share"] - ident729["enhanced_share"]) < 1e-9
    # Rejected control: constant 0.5 s_global (the v9/diluted score).
    kctl, _, _, _, _, _, nwctl = kernel(blocks, sig, cal["curvatures"], cal["gain"],
                                        np.linalg.norm(cal["curvatures"]), norm="constant")
    arr_ctl = build(ZDR, a, ids, kctl)
    ctl9v = np.asarray(ref9["valid"], bool) & np.asarray(arr_ctl["valid"], bool)
    out["arms"]["graphrecip"] = {
        "alpha": KR.asymmetry(cal["curvatures"]), "rho": KR.negative_mass(cal["curvatures"]) / AREF,
        "gate": KR.signed_local_gate(KR.negative_mass(cal["curvatures"]) / AREF),
        "gain": cal["gain"],
        "abs_weight_effective": KR.effective_abs_weight(cal["curvatures"]),
        "norm_weight_effective": KR.effective_norm_weight(cal["curvatures"]),
        "local_weight_effective": KR.effective_local_weight(cal["curvatures"]),
        "calibration_sha256": cal["sha256"], "calibration_content_digest": cal["content_digest"],
        "motif_edges": int(a.nnz),
        "kernel_v17": stats(kr),
        "kernel_v9": stats(k9),
        "kernel_v16": stats(k16),
        "kernel_729_field": stats(k729),
        "kernel_729_identity": {"min": 0.6102366657817285, "max": 1.6386328860507127,
                                "mean": 1.0640124038963719, "enhanced_share": 0.48714365567356066},
        "field_pearson_v17_vs_v9": float(np.corrcoef(kr, k9)[0, 1]),
        "field_spearman_v17_vs_v9": float(sstats.spearmanr(kr, k9).correlation),
        "field_pearson_v17_vs_v16": float(np.corrcoef(kr, k16)[0, 1]),
        "field_spearman_v17_vs_v16": float(sstats.spearmanr(kr, k16).correlation),
        "field_pearson_v17_vs_729": float(np.corrcoef(kr, k729)[0, 1]),
        "field_spearman_v17_vs_729": float(sstats.spearmanr(kr, k729).correlation),
        "max_field_abs_vs_v9": float(np.max(np.abs(kr - k9))),
        "procrustes_v17_vs_v16": procrustes(
            np.asarray(ref16["coords"], float)[v16v], np.asarray(arr["coords"], float)[v16v]),
        "procrustes_v17_vs_v15": procrustes(
            np.asarray(ref15["coords"], float)[v15v], np.asarray(arr["coords"], float)[v15v]),
        "procrustes_v17_vs_v9": procrustes(
            np.asarray(ref9["coords"], float)[v9v], np.asarray(arr["coords"], float)[v9v]),
        "procrustes_v17_vs_729": procrustes(
            np.asarray(ref729["coords"], float)[v729v], np.asarray(arr["coords"], float)[v729v]),
        "control_norm05": {
            "norm_weight_effective": nwctl,
            "field_pearson_vs_v9": float(np.corrcoef(kctl, k9)[0, 1]),
            "procrustes_vs_v9": procrustes(
                np.asarray(ref9["coords"], float)[ctl9v], np.asarray(arr_ctl["coords"], float)[ctl9v]),
            "procrustes_vs_v16": procrustes(
                np.asarray(ref16["coords"], float)[v16v], np.asarray(arr_ctl["coords"], float)[v16v]),
            "kernel": stats(kctl)},
        "spectrum_v17": spectrum(gr),
        "shared_valid_vs_v16": int(v16v.sum()),
        "shared_valid_vs_v9": int(v9v.sum()),
        "shared_valid_vs_729": int(v729v.sum())}

    (ROOT / "results/research/issue810/DIAGNOSIS.json").write_text(json.dumps(out, indent=2) + "\n")
    for arm, row in out["arms"].items():
        print(arm, "rho=%.6f alpha=%.2e gate=%.6f abs=%.6f norm=%.6f lw=%.6f" % (
            row["rho"], row["alpha"], row["gate"], row["abs_weight_effective"],
            row["norm_weight_effective"], row["local_weight_effective"]))
        k = row["kernel_v17"]
        print("  v17 min/q25/q50/q75/max mean/std/enh %.4f/%.4f/%.4f/%.4f/%.4f %.4f/%.4f/%.3f" % (
            k["min"], k["q25"], k["q50"], k["q75"], k["max"], k["mean"], k["std"], k["enhanced_share"]))
        if arm == "graphrecip":
            print("  v17 vs v9/v16/729 pearson %.4f/%.4f/%.4f spearman %.4f/%.4f/%.4f" % (
                row["field_pearson_v17_vs_v9"], row["field_pearson_v17_vs_v16"],
                row["field_pearson_v17_vs_729"], row["field_spearman_v17_vs_v9"],
                row["field_spearman_v17_vs_v16"], row["field_spearman_v17_vs_729"]))
            print("  procrustes v17 vs v16/v15/v9/729 %.4f/%.4f/%.4f/%.4f" % (
                row["procrustes_v17_vs_v16"]["residual_frobenius"],
                row["procrustes_v17_vs_v15"]["residual_frobenius"],
                row["procrustes_v17_vs_v9"]["residual_frobenius"],
                row["procrustes_v17_vs_729"]["residual_frobenius"]))
            print("  control norm=0.5: pearson vs v9 %.4f, procrustes vs v9/v16 %.4f/%.4f" % (
                row["control_norm05"]["field_pearson_vs_v9"],
                row["control_norm05"]["procrustes_vs_v9"]["residual_frobenius"],
                row["control_norm05"]["procrustes_vs_v16"]["residual_frobenius"]))
        else:
            ref = "v13" if arm == "graphm3" else "v11"
            print("  v17 vs %s pearson/spearman %.4f/%.4f, procrustes %.4f (shared %d)" % (
                ref, row["field_pearson_v17_vs_" + ref], row["field_spearman_v17_vs_" + ref],
                row["procrustes_v17_vs_" + ref]["residual_frobenius"], row["shared_valid"]))


if __name__ == "__main__":
    main()
