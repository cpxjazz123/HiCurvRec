"""Issue #827 diagnosis: K_geo v20 on graphm4 vs v11/v5/curvdiff.

Builds the v20 target field and spectrum on the frozen graphm4 calibration, computes the
v11 reference field/spectrum, and reports the RANK=32 Procrustes residuals against v11
(2,340), v5 (2,368) and the #553 curvdiff target (2,313).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats as sstats

ROOT = Path(__file__).resolve().parents[3]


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
    vals = svds(g.astype(np.float64), k=32, which="LM", v0=np.ones(g.shape[0]),
                tol=1e-10, maxiter=10000)[1]
    vals = np.sort(vals)[::-1]
    return {"top10": [float(x) for x in vals[:10]],
            "effective_rank": float(vals.sum() ** 2 / (vals ** 2).sum())}


def clean():
    for mod in ("geokernel_v20_m4", "geokernel_v11_m4", "graphm4", "graphcoord",
                "zero_diag", "curvdiff_m4"):
        sys.modules.pop(mod, None)


def main():
    out = {"schema": "genrec.issue827.diagnosis/1", "issue": 827,
           "arm": "TIGER_2018_graphm4_geokernel_v20_rq", "choice": "V20_ON_M4"}

    # ---------------- v20 ----------------
    sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq"))
    import geokernel_v20_m4 as K  # noqa: E402
    import graphm4 as GM4  # noqa: E402
    import graphcoord as GC  # noqa: E402
    import zero_diag as ZD  # noqa: E402
    cal = K.load_calibration()
    graph = GC.load_adjacency(ROOT.joinpath(*GC.GRAPH_REL))
    a = GM4.square_motif_adjacency(graph)
    ids = np.asarray(np.load(ROOT.joinpath(*GC.ITEMS_REL)), dtype=np.int64)
    _, _, blocks = K._edge_block_distances(a, cal)
    sig = np.array([np.quantile(blocks[:, k], .5) for k in range(blocks.shape[1])])
    k20 = K.kernel_value(blocks, sig, cal["curvatures"], cal["gain"])
    out20, _ = K.weighted_adjacency(a, blocks, sig, cal["curvatures"], cal["gain"])
    _, g20, _ = ZD.zero_diag_diffusion_matrix(out20)
    identity = K.load_identity()
    t20 = np.load(identity["target_path"])
    sys.path.pop(0)
    clean()

    # ---------------- v11 ----------------
    sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v11_rq"))
    import geokernel_v11_m4 as K11  # noqa: E402
    import graphm4 as GM4b  # noqa: E402
    import graphcoord as GCb  # noqa: E402
    import zero_diag as ZDb  # noqa: E402
    cal11 = K11.load_calibration()
    graph11 = GCb.load_adjacency(ROOT.joinpath(*GCb.GRAPH_REL))
    a11 = GM4b.square_motif_adjacency(graph11)
    _, _, blocks11 = K11._edge_block_distances(a11, cal11)
    sig11 = np.array([np.quantile(blocks11[:, k], .5) for k in range(blocks11.shape[1])])
    k11 = K11.kernel_value(blocks11, sig11, cal11["curvatures"], cal11["gain"])
    out11, _ = K11.weighted_adjacency(a11, blocks11, sig11, cal11["curvatures"], cal11["gain"])
    _, g11, _ = ZDb.zero_diag_diffusion_matrix(out11)
    sys.path.pop(0)
    clean()

    t11 = np.load(ROOT / "results/research/issue787/graphm4_geokernel_v11_coords.npz")
    t5 = np.load(ROOT / "results/research/issue753/graphm4_geokernel_v5_coords.npz")
    t553 = np.load(ROOT / "results/research/issue553/motif_m4_curvdiff_coords.npz")
    v20 = np.asarray(t20["valid"], bool)
    v11v = v20 & np.asarray(t11["valid"], bool)
    v5v = v20 & np.asarray(t5["valid"], bool)
    v553 = v20 & np.asarray(t553["valid"], bool)
    v5_identity = json.loads((ROOT / "results/research/issue753/graphm4_geokernel_v5_identity.json").read_text())
    v11_identity = json.loads((ROOT / "results/research/issue787/graphm4_geokernel_v11_identity.json").read_text())

    k20s = stats(k20)
    k11s = stats(k11)
    spec20 = spectrum(g20)
    spec11 = spectrum(g11)
    out["m4"] = {
        "gain": float(cal["gain"]), "curvatures": cal["curvatures"].tolist(),
        "anisotropy": K.anisotropy(cal["curvatures"]),
        "transition": K.score_transition(cal["curvatures"]),
        "effective_abs_weight": K.effective_abs_weight(cal["curvatures"]),
        "effective_norm_weight": K.effective_norm_weight(cal["curvatures"]),
        "effective_local_weight": K.effective_local_weight(cal["curvatures"]),
        "kernel_v20": k20s, "kernel_v11": k11s,
        "kernel_v5_identity": {k: v5_identity[k] for k in
                               ("kernel_min", "kernel_mean", "enhanced_share")},
        "kernel_v11_identity": {k: v11_identity[k] for k in
                                ("kernel_min", "kernel_mean", "enhanced_share")},
        "field_pearson_v20_vs_v11": float(np.corrcoef(k20, k11)[0, 1]),
        "field_spearman_v20_vs_v11": float(sstats.spearmanr(k20, k11).correlation),
        "field_max_abs_v20_vs_v11": float(np.max(np.abs(k20 - k11))),
        "spectrum_v20": spec20, "spectrum_v11": spec11,
        "effective_rank_v20": spec20["effective_rank"],
        "effective_rank_v11": spec11["effective_rank"],
        "procrustes_v20_vs_v11": procrustes(np.asarray(t11["coords"], float)[v11v],
                                            np.asarray(t20["coords"], float)[v11v]),
        "procrustes_v20_vs_v5": procrustes(np.asarray(t5["coords"], float)[v5v],
                                           np.asarray(t20["coords"], float)[v5v]),
        "procrustes_v20_vs_curvdiff_553": procrustes(np.asarray(t553["coords"], float)[v553],
                                                     np.asarray(t20["coords"], float)[v553]),
        "shared_valid_vs_v11": int(v11v.sum()), "shared_valid_vs_v5": int(v5v.sum()),
        "shared_valid_vs_553": int(v553.sum()),
        "transition_low": K.TRANSITION_LOW, "transition_width": K.TRANSITION_WIDTH,
        "target": {"path": identity["target_path"], "sha256": identity["target_sha256"],
                   "content_digest": identity["target_digest"], "valid": identity["valid"]},
    }
    path = ROOT / "results/research/issue827/DIAGNOSIS.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    m = out["m4"]
    print("m4 a=%.6f w=%.3f gain=%.6f" % (m["anisotropy"], m["transition"], m["gain"]))
    print("v20 K[%.4f,%.4f] mean %.4f enh %.3f" % (
        m["kernel_v20"]["min"], m["kernel_v20"]["max"],
        m["kernel_v20"]["mean"], m["kernel_v20"]["enhanced_share"]))
    print("v11 K[%.4f,%.4f] mean %.4f enh %.3f" % (
        m["kernel_v11"]["min"], m["kernel_v11"]["max"],
        m["kernel_v11"]["mean"], m["kernel_v11"]["enhanced_share"]))
    print("pearson/spearman %.4f/%.4f maxabs %.4f" % (
        m["field_pearson_v20_vs_v11"], m["field_spearman_v20_vs_v11"],
        m["field_max_abs_v20_vs_v11"]))
    print("eff rank v20/v11 %.3f/%.3f" % (m["effective_rank_v20"], m["effective_rank_v11"]))
    print("procrustes vs v11/v5/553 %.4f/%.4f/%.4f" % (
        m["procrustes_v20_vs_v11"]["residual_frobenius"],
        m["procrustes_v20_vs_v5"]["residual_frobenius"],
        m["procrustes_v20_vs_curvdiff_553"]["residual_frobenius"]))


if __name__ == "__main__":
    main()
