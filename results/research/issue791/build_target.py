"""Build the #791 graphm3 K_geo v11 target, identity, sidecar and drift report."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "tools/research/stage2/contract.py").is_file())
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v11_rq"
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import graphm3 as GM3  # noqa: E402
import geokernel_v11_m3 as K  # noqa: E402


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

    frozen_path = ROOT / "results/research/issue572/motif_tri_curvdiff2_coords.npz"
    frozen = np.load(frozen_path)
    frozen_valid = np.asarray(frozen["valid"], dtype=bool)
    frozen_coords = np.asarray(frozen["coords"], dtype=np.float64)
    valid = np.asarray(arrays["valid"], dtype=bool) & frozen_valid
    report = {
        "schema": "genrec.issue791.target_compare/1",
        "v11_target": {"path": str(Path(identity["target_path"]).relative_to(ROOT)),
                       "sha256": identity["target_sha256"],
                       "content_digest": identity["target_digest"]},
        "frozen_m3_target": {
            "path": "results/research/issue572/motif_tri_curvdiff2_coords.npz",
            "sha256": K._sha256(frozen_path)},
        "shared_valid": int(valid.sum()),
        "procrustes_v11_onto_frozen_m3": procrustes(
            frozen_coords[valid], np.asarray(arrays["coords"], dtype=np.float64)[valid]),
    }
    (ROOT / "results/research/issue791/TARGET_COMPARE.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")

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
        "procrustes": report["procrustes_v11_onto_frozen_m3"],
    }, indent=2))


if __name__ == "__main__":
    main()
