"""Build the #808 graphrecip K_geo v16 target, identity, sidecar and reference comparisons."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "tools/research/stage2/contract.py").is_file())
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v16_rq"
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import graphrecip as GR  # noqa: E402
import geokernel_v16_recip as K  # noqa: E402


def procrustes(a: np.ndarray, b: np.ndarray) -> dict:
    ac = a - a.mean(axis=0, keepdims=True)
    bc = b - b.mean(axis=0, keepdims=True)
    na, nb = np.linalg.norm(ac), np.linalg.norm(bc)
    u, s, vt = np.linalg.svd(bc.T @ ac)
    fitted = (s.sum() / nb ** 2) * bc @ (u @ vt)
    return {"scale": float(s.sum() / nb ** 2),
            "residual_frobenius": float(np.linalg.norm(ac - fitted) / na)}


def main() -> None:
    forward = GR.load_forward(ROOT.joinpath(*GR.FORWARD_REL))
    ids = np.asarray(np.load(ROOT.joinpath(*GC.ITEMS_REL)), dtype=np.int64)
    calibration = K.load_calibration()
    arrays, identity = K.build_target(forward, ids, calibration=calibration)
    target, identity_path = K.save_target(arrays, identity)
    identity = json.loads(Path(identity_path).read_text())
    c = np.asarray(identity["curvatures"], dtype=np.float64)
    sidecar = {
        "schema": "genrec.curvature_gain.target_identity/1",
        "path": str(Path(identity["target_path"]).relative_to(ROOT)),
        "sha256": identity["target_sha256"],
        "content_digest": identity["target_digest"],
        "rule_id": identity["rule_id"],
        "curvatures": c.tolist(),
        "weights": (c / (np.abs(c).sum() + 1e-30)).tolist(),
        "abs_weights": (np.abs(c) / np.abs(c).sum()).tolist(),
        "sigmas": identity["sigmas"],
        "gain": identity["gain"],
        "curvature_gain": identity["curvature_gain"],
        "curvature_reference_norm": identity["curvature_reference_norm"],
        "negative_mass": identity["negative_mass"],
        "asymmetry": identity["asymmetry"],
        "asymmetry_ref": identity["asymmetry_ref"],
        "asymmetry_rule": identity["asymmetry_rule"],
        "balanced_centering": identity["balanced_centering"],
        "z_median": identity["z_median"],
        "balanced_cap": identity["balanced_cap"],
        "wedge_gain_ref": identity["wedge_gain_ref"],
        "robust_scale": identity["robust_scale"],
        "robust_scale_quantile": identity["robust_scale_quantile"],
        "abs_weight": identity["abs_weight"],
        "abs_weight_effective": identity["abs_weight_effective"],
        "amplitude_gate_rule": identity["amplitude_gate_rule"],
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
        "local_block_weights": identity["local_block_weights"],
        "local_block_weight_mode": identity["local_block_weight_mode"],
        "local_weight_effective": identity["local_weight_effective"],
        "signed_gate": identity["signed_gate"],
        "signed_gate_rule": identity["signed_gate_rule"],
    }
    (TREE / "target_identity.json").write_text(json.dumps(sidecar, indent=2) + "\n",
                                               encoding="utf-8")

    refs = {
        "v15": ROOT / "results/research/issue805/graphrecip_geokernel_v15_coords.npz",
        "v9": ROOT / "results/research/issue770/graphrecip_geokernel_v9_coords.npz",
    }
    report = {
        "schema": "genrec.issue808.target_compare/1",
        "v16_target": {"path": str(Path(identity["target_path"]).relative_to(ROOT)),
                       "sha256": identity["target_sha256"],
                       "content_digest": identity["target_digest"]},
        "references": {},
    }
    for name, path in refs.items():
        ref = np.load(path)
        valid = np.asarray(ref["valid"], bool) & np.asarray(arrays["valid"], bool)
        report["references"][name] = {
            "path": str(path.relative_to(ROOT)), "sha256": K._sha256(path),
            "shared_valid": int(valid.sum()),
            "procrustes_v16_onto_ref": procrustes(
                np.asarray(ref["coords"], float)[valid],
                np.asarray(arrays["coords"], float)[valid]),
        }
    (ROOT / "results/research/issue808/TARGET_COMPARE.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "target": str(target), "identity": str(identity_path),
        "sidecar": str(TREE / "target_identity.json"),
        "sha256": identity["target_sha256"], "content_digest": identity["target_digest"],
        "valid": int(np.asarray(arrays["valid"]).sum()),
        "curvatures": identity["curvatures"], "sigmas": identity["sigmas"],
        "gain": identity["gain"], "asymmetry": identity["asymmetry"],
        "balanced_cap": identity["balanced_cap"], "z_median": identity["z_median"],
        "robust_scale": identity["robust_scale"],
        "kernel_min": identity["kernel_min"], "kernel_max": identity["kernel_max"],
        "kernel_mean": identity["kernel_mean"],
        "enhanced_share": identity["enhanced_share"],
        "procrustes": {k: v["procrustes_v16_onto_ref"] for k, v in report["references"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
