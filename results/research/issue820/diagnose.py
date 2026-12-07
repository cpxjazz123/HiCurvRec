"""Issue #820 diagnosis: v18 vs #773/#774 v9 on the directed FFL field + five-motif regimes."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "tools/research/stage2/contract.py").is_file())
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v18_rq"
sys.path.insert(0, str(TREE))
import graphffl as GF  # noqa: E402
import geokernel_v18_ffl as K  # noqa: E402


def procrustes(a: np.ndarray, b: np.ndarray) -> dict:
    ac = a - a.mean(axis=0, keepdims=True)
    bc = b - b.mean(axis=0, keepdims=True)
    na, nb = np.linalg.norm(ac), np.linalg.norm(bc)
    u, s, vt = np.linalg.svd(bc.T @ ac)
    fitted = (s.sum() / nb ** 2) * bc @ (u @ vt)
    return {"scale": float(s.sum() / nb ** 2),
            "residual_frobenius": float(np.linalg.norm(ac - fitted) / na)}


def stats(w: np.ndarray) -> dict:
    w = np.asarray(w, dtype=np.float64)
    return {
        "min": float(w.min()), "q25": float(np.quantile(w, .25)),
        "q50": float(np.quantile(w, .50)), "q75": float(np.quantile(w, .75)),
        "max": float(w.max()), "mean": float(w.mean()), "std": float(w.std()),
        "enhanced_share": float((w > 1).mean()), "damped_share": float((w < 1).mean()),
    }


def v9_field(blocks, sigmas, curvatures, gain):
    b = np.asarray(blocks, float); s = np.asarray(sigmas, float)
    c = np.asarray(curvatures, float)
    r = (b / s.reshape(1, -1)) ** 2
    s_global = 1.0 - r.mean(axis=1)
    w = c / (np.abs(c).sum() + 1e-30)
    s_local = (w.reshape(1, -1) * (1.0 - r)).sum(axis=1)
    z = K.NORM_WEIGHT * s_global + s_local
    return np.exp(np.clip(float(gain) * np.tanh(z), -50.0, 50.0)), z


MOTIFS = {
    "graphwedge_v11": {"curvatures": [-0.31871452927589417, 0.6222178339958191,
                                       0.6609480381011963, 0.6450862288475037],
                       "gain": 0.40509366091111926, "rule": "v11 asymmetric envelope"},
    "graphm4_v11": {"curvatures": [0.06044502556324005, 0.3088015615940094,
                                    0.06943120062351227, 0.515109658241272],
                    "gain": 0.11637523745540235, "rule": "v11 balanced"},
    "graphm3_v13": {"curvatures": [0.591745913028717, 0.5432589650154114,
                                    0.5109094381332397, 0.3813362121582031],
                    "gain": 0.16092168717454267, "rule": "v13 balanced"},
    "graphrecip_v18": {"curvatures": [-0.9943333268165588, -0.994149923324585,
                                      0.4974428117275238, 0.18547070026397705],
                       "gain": 0.46827845433839166, "rule": "v18 restored v9 field"},
}


def regime(curvatures, gain: float) -> dict:
    c = np.asarray(curvatures, float)
    rho = K.negative_mass(c) / K.ASYMMETRY_REF
    alpha = K.asymmetry(c)
    gate = K.signed_local_gate(rho)
    branch = ("asymmetric_envelope" if alpha > 0.5 else
              ("signed_tanh" if gate > 0.5 else "balanced_all_positive"))
    return {"rho": float(rho), "alpha": float(alpha), "gate": float(gate),
            "abs_weight_effective": K.effective_abs_weight(c),
            "norm_weight_effective": K.effective_norm_weight(c),
            "local_weight_effective": K.effective_local_weight(c),
            "branch": branch}


def main() -> None:
    cal = K.load_calibration()
    c = np.asarray(cal["curvatures"], float)
    forward = GF.load_forward(ROOT.joinpath(*GF.FORWARD_REL))
    a, w = GF.ffl_adjacency(forward)
    rows, cols, blocks = K._directed_edge_distances(w, cal)
    sigmas = tuple(float(np.quantile(blocks[:, k], 0.5)) for k in range(4))
    k18 = K.kernel_value(blocks, sigmas, c, cal["gain"])
    k9, z9 = v9_field(blocks, sigmas, c, cal["gain"])
    ref = json.loads((ROOT / "results/research/issue773/graphffl_geokernel_identity.json").read_text())
    ref_stats = {key: ref[key] for key in ("kernel_min", "kernel_q25", "kernel_q50", "kernel_q75",
                                           "kernel_max", "kernel_mean", "enhanced_share",
                                           "damped_share")}
    k9_stats = stats(k9)
    drift = {"kernel_min": abs(k9_stats["min"] - ref_stats["kernel_min"]),
             "kernel_q25": abs(k9_stats["q25"] - ref_stats["kernel_q25"]),
             "kernel_q50": abs(k9_stats["q50"] - ref_stats["kernel_q50"]),
             "kernel_q75": abs(k9_stats["q75"] - ref_stats["kernel_q75"]),
             "kernel_max": abs(k9_stats["max"] - ref_stats["kernel_max"]),
             "kernel_mean": abs(k9_stats["mean"] - ref_stats["kernel_mean"]),
             "enhanced_share": abs(k9_stats["enhanced_share"] - ref_stats["enhanced_share"]),
             "damped_share": abs(k9_stats["damped_share"] - ref_stats["damped_share"])}

    identity = K.load_identity()
    t18 = np.load(identity["target_path"])
    t9 = np.load(ROOT / "results/research/issue773/graphffl_geokernel_coords.npz")
    te = np.load(ROOT / "results/research/issue498/motif_ffl_coords.npz")
    v18 = np.asarray(t18["valid"], bool); v9 = np.asarray(t9["valid"], bool); ve = np.asarray(te["valid"], bool)
    shared9 = v18 & v9; shared_e = v18 & ve

    five = {}
    for name, spec in MOTIFS.items():
        five[name] = {**regime(spec["curvatures"], spec["gain"]), "gain": spec["gain"],
                      "rule": spec["rule"]}
    five["graphffl_v18"] = {**regime(c, cal["gain"]), "gain": cal["gain"],
                            "rule": "v18 balanced all-positive (this issue)"}
    for name, row in five.items():
        row["formula_reduction"] = {
            "asymmetric_envelope": "v11 affine envelope on the raw score",
            "balanced_all_positive": "v13 f_bal(z-q50) with cap=WEDGE_GAIN_REF/g",
            "signed_tanh": "v9 tanh(0.5 s_global + s_local_signed)",
        }[row["branch"]]

    report = {
        "schema": "genrec.issue820.diagnosis/1",
        "issue": 820,
        "arm": "TIGER_2018_graphffl_geokernel_v18_rq",
        "choice": "UNIFIED_V18_ON_DIRECTED_FFL",
        "directed": True,
        "calibration": {"path": str(cal["path"].relative_to(ROOT)),
                        "sha256": cal["sha256"], "content_digest": cal["content_digest"],
                        "curvatures": c.tolist(), "block_scales": cal["block_scales"].tolist(),
                        "gain": float(cal["gain"])},
        "graph": {"forward_sha256": GF.FORWARD_SHA256, "ffl_binary_edges": int(a.nnz),
                  "ffl_directed_edges": int(w.nnz),
                  "asymmetric_edges": int((w - w.T).nnz)},
        "kernel_v18": stats(k18),
        "kernel_v9_773": stats(k9),
        "v9_reference_kernel": ref_stats,
        "v9_reference_max_abs_drift": max(drift.values()),
        "v9_reference_drift": drift,
        "field_pearson_v18_vs_v9": float(pearsonr(k18, k9).statistic),
        "field_spearman_v18_vs_v9": float(spearmanr(k18, k9).statistic),
        "field_max_abs_vs_v9": float(np.max(np.abs(k18 - k9))),
        "z_v9_stats": {"min": float(z9.min()), "max": float(z9.max()),
                       "mean": float(z9.mean())},
        "procrustes_v18_vs_v9_773": procrustes(np.asarray(t9["coords"], float)[shared9],
                                               np.asarray(t18["coords"], float)[shared9]),
        "procrustes_v18_vs_euclidean_498": procrustes(np.asarray(te["coords"], float)[shared_e],
                                                      np.asarray(t18["coords"], float)[shared_e]),
        "shared_valid": {"vs_v9_773": int(shared9.sum()), "vs_euclidean_498": int(shared_e.sum())},
        "five_motif_regimes": five,
        "target": {"path": identity["target_path"], "sha256": identity["target_sha256"],
                   "content_digest": identity["target_digest"], "valid": identity["valid"]},
    }
    out = ROOT / "results/research/issue820/DIAGNOSIS.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "kernel_v18", "kernel_v9_773", "v9_reference_max_abs_drift",
        "field_pearson_v18_vs_v9", "field_spearman_v18_vs_v9", "field_max_abs_vs_v9",
        "procrustes_v18_vs_v9_773", "procrustes_v18_vs_euclidean_498",
        "shared_valid", "graph")}, indent=1))
    for name, row in five.items():
        print(name, row["branch"], "rho=%.6f alpha=%.3e gate=%.6f" %
              (row["rho"], row["alpha"], row["gate"]))


if __name__ == "__main__":
    main()
