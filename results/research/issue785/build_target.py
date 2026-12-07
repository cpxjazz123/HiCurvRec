"""Build the #785 graphwedge K_geo v11 target, its identity, its sidecar and the v5 comparison."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "tools/research/stage2/contract.py").is_file())
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v11_rq"
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import graphwedge as GW  # noqa: E402
import geokernel_v11_wedge as K  # noqa: E402


def procrustes(a: np.ndarray, b: np.ndarray) -> dict:
    ac = a - a.mean(axis=0, keepdims=True)
    bc = b - b.mean(axis=0, keepdims=True)
    na, nb = np.linalg.norm(ac), np.linalg.norm(bc)
    u, s, vt = np.linalg.svd(bc.T @ ac)
    fitted = (s.sum() / nb ** 2) * bc @ (u @ vt)
    return {"scale": float(s.sum() / nb ** 2),
            "residual_frobenius": float(np.linalg.norm(ac - fitted) / na)}


def main() -> None:
    graph = GW.load_undirected(ROOT.joinpath(*GW.GRAPH_REL))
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

    v5 = np.load(ROOT / "results/research/issue751/graphwedge_geokernel_v5_coords.npz")
    v5_valid = np.asarray(v5["valid"], dtype=bool)
    v5_coords = np.asarray(v5["coords"], dtype=np.float64)
    valid = np.asarray(arrays["valid"], dtype=bool) & v5_valid
    cmp = {
        "schema": "genrec.issue785.target_compare/1",
        "v11_target": {"path": str(Path(identity["target_path"]).relative_to(ROOT)),
                       "sha256": identity["target_sha256"],
                       "content_digest": identity["target_digest"]},
        "v5_target": {"path": "results/research/issue751/graphwedge_geokernel_v5_coords.npz",
                      "valid": int(v5_valid.sum())},
        "v10_reference_residual": 0.38531001611352156,
        "shared_valid": int(valid.sum()),
        "procrustes_v11_onto_v5": procrustes(v5_coords[valid],
                                             np.asarray(arrays["coords"], dtype=np.float64)[valid]),
    }
    (ROOT / "results/research/issue785/TARGET_COMPARE.json").write_text(
        json.dumps(cmp, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "target": str(target), "identity": str(identity_path),
        "sidecar": str(TREE / "target_identity.json"),
        "sha256": identity["target_sha256"], "content_digest": identity["target_digest"],
        "valid": int(np.asarray(arrays["valid"]).sum()),
        "curvatures": identity["curvatures"], "weights": identity["weights"],
        "sigmas": identity["sigmas"], "gain": identity["gain"],
        "curvature_gain": identity["curvature_gain"],
        "abs_weight": identity["abs_weight"], "norm_weight": identity["norm_weight"],
        "local_weight": identity["local_weight"],
        "affine_intercept": identity["affine_intercept"],
        "affine_slope": identity["affine_slope"],
        "envelope_lo": identity["envelope_lo"], "envelope_hi": identity["envelope_hi"],
        "kernel_min": identity["kernel_min"], "kernel_max": identity["kernel_max"],
        "kernel_mean": identity["kernel_mean"],
        "enhanced_share": identity["enhanced_share"],
        "damped_share": identity["damped_share"],
        "procrustes": cmp["procrustes_v11_onto_v5"],
    }, indent=2))


if __name__ == "__main__":
    main()
