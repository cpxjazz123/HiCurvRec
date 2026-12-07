"""Build the #796 graphm3 K_geo v13 target, identity, sidecar and v12 comparison."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "tools/research/stage2/contract.py").is_file())
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v13_rq"
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import geokernel_v13_m3 as K  # noqa: E402


def procrustes(a: np.ndarray, b: np.ndarray) -> dict:
    ac = a - a.mean(axis=0, keepdims=True)
    bc = b - b.mean(axis=0, keepdims=True)
    na, nb = np.linalg.norm(ac), np.linalg.norm(bc)
    u, s, vt = np.linalg.svd(bc.T @ ac)
    fitted = (s.sum() / nb ** 2) * bc @ (u @ vt)
    return {"scale": float(s.sum() / nb ** 2),
            "residual_frobenius": float(np.linalg.norm(ac - fitted) / na)}


def main() -> None:
    graph = GC.load_adjacency(ROOT.joinpath(*GC.GRAPH_REL))
    ids = np.asarray(np.load(ROOT.joinpath(*GC.ITEMS_REL)), dtype=np.int64)
    calibration = K.load_calibration()
    arrays, identity = K.build_target(graph, ids, calibration=calibration)
    target, identity_path = K.save_target(arrays, identity)
    identity = json.loads(Path(identity_path).read_text())
    c = np.asarray(identity["curvatures"], dtype=np.float64)
    weights = c / (np.abs(c).sum() + 1e-30)
    sidecar = {
        "schema": "genrec.curvature_gain.target_identity/1",
        "path": str(Path(identity["target_path"]).relative_to(ROOT)),
        "sha256": identity["target_sha256"],
        "content_digest": identity["target_digest"],
        "rule_id": identity["rule_id"],
        "curvatures": c.tolist(),
        "weights": weights.tolist(),
        "abs_weights": (np.abs(c) / np.abs(c).sum()).tolist(),
        "sigmas": identity["sigmas"],
        "gain": identity["gain"],
        "curvature_gain": identity["curvature_gain"],
        "curvature_reference_norm": identity["curvature_reference_norm"],
        "negative_mass": identity["negative_mass"],
        "asymmetry": identity["asymmetry"],
        "asymmetry_ref": identity["asymmetry_ref"],
        "balanced_cap": identity["balanced_cap"],
        "wedge_gain_ref": identity["wedge_gain_ref"],
        "robust_scale": identity["robust_scale"],
        "robust_scale_quantile": identity["robust_scale_quantile"],
        "abs_weight": identity["abs_weight"],
        "norm_weight": identity["norm_weight"],
        "local_weight": identity["local_weight"],
        "amplitude_map": identity["amplitude_map"],
        "affine_intercept": identity["affine_intercept"],
        "affine_slope": identity["affine_slope"],
        "envelope_lo": identity["envelope_lo"],
        "envelope_hi": identity["envelope_hi"],
        "kernel_min": identity["kernel_min"],
        "kernel_q25": identity["kernel_q25"],
        "kernel_q50": identity["kernel_q50"],
        "kernel_q75": identity["kernel_q75"],
        "kernel_max": identity["kernel_max"],
        "kernel_mean": identity["kernel_mean"],
        "enhanced_share": identity["enhanced_share"],
        "damped_share": identity["damped_share"],
        "motif_edges": identity["motif_edges"],
    }
    (TREE / "target_identity.json").write_text(json.dumps(sidecar, indent=2) + "\n",
                                               encoding="utf-8")

    v12 = np.load(ROOT / "results/research/issue794/graphm3_geokernel_v12_coords.npz")
    v12_valid = np.asarray(v12["valid"], dtype=bool)
    v12_coords = np.asarray(v12["coords"], dtype=np.float64)
    valid = np.asarray(arrays["valid"], dtype=bool) & v12_valid
    report = {
        "schema": "genrec.issue796.target_compare/1",
        "v13_target": {"path": str(Path(identity["target_path"]).relative_to(ROOT)),
                       "sha256": identity["target_sha256"],
                       "content_digest": identity["target_digest"]},
        "v12_target": {"path": "results/research/issue794/graphm3_geokernel_v12_coords.npz",
                       "sha256": K._sha256(ROOT / "results/research/issue794/graphm3_geokernel_v12_coords.npz")},
        "shared_valid": int(valid.sum()),
        "procrustes_v13_onto_v12": procrustes(
            v12_coords[valid], np.asarray(arrays["coords"], dtype=np.float64)[valid]),
    }
    (ROOT / "results/research/issue796/TARGET_COMPARE.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "target": str(target), "identity": str(identity_path),
        "sidecar": str(TREE / "target_identity.json"),
        "sha256": identity["target_sha256"], "content_digest": identity["target_digest"],
        "valid": int(np.asarray(arrays["valid"]).sum()),
        "curvatures": identity["curvatures"], "weights": identity["weights"],
        "sigmas": identity["sigmas"], "gain": identity["gain"],
        "negative_mass": identity["negative_mass"], "asymmetry": identity["asymmetry"],
        "balanced_cap": identity["balanced_cap"], "robust_scale": identity["robust_scale"],
        "kernel_min": identity["kernel_min"], "kernel_max": identity["kernel_max"],
        "kernel_mean": identity["kernel_mean"],
        "enhanced_share": identity["enhanced_share"],
        "damped_share": identity["damped_share"],
        "procrustes_vs_v12": report["procrustes_v13_onto_v12"],
    }, indent=2))


if __name__ == "__main__":
    main()
