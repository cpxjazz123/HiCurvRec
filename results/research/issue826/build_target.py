"""Build the #820 graphffl K_geo v18 directed target, identity and sidecar."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "tools/research/stage2/contract.py").is_file())
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v20_rq"
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import graphffl as GF  # noqa: E402
import geokernel_v20_ffl as K  # noqa: E402


def procrustes(a: np.ndarray, b: np.ndarray) -> dict:
    ac = a - a.mean(axis=0, keepdims=True)
    bc = b - b.mean(axis=0, keepdims=True)
    na, nb = np.linalg.norm(ac), np.linalg.norm(bc)
    u, s, vt = np.linalg.svd(bc.T @ ac)
    fitted = (s.sum() / nb ** 2) * bc @ (u @ vt)
    return {"scale": float(s.sum() / nb ** 2),
            "residual_frobenius": float(np.linalg.norm(ac - fitted) / na)}


def main() -> None:
    forward = GF.load_forward(ROOT.joinpath(*GF.FORWARD_REL))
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
        "signed_gate": identity["signed_gate"],
        "signed_gate_rule": identity["signed_gate_rule"],
        "balanced_cap": identity["balanced_cap"],
        "wedge_gain_ref": identity["wedge_gain_ref"],
        "robust_scale_quantile": identity["robust_scale_quantile"],
        "abs_weight": identity["abs_weight"],
        "abs_weight_effective": identity["abs_weight_effective"],
        "norm_weight": identity["norm_weight"],
        "norm_weight_effective": identity["norm_weight_effective"],
        "norm_weight_rule": identity["norm_weight_rule"],
        "local_weight": identity["local_weight"],
        "local_weight_effective": identity["local_weight_effective"],
        "amplitude_map": identity["amplitude_map"],
        "amplitude_gate_rule": identity["amplitude_gate_rule"],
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
        "directed": identity["directed"],
        "asymmetric_edges": identity["asymmetric_edges"],
        "local_block_weights": identity["local_block_weights"],
        "local_block_weight_mode": identity["local_block_weight_mode"],
        "valid": identity["valid"],
    }
    (TREE / "target_identity.json").write_text(json.dumps(sidecar, indent=2) + "\n",
                                               encoding="utf-8")

    refs = {
        "v18_822": ROOT / "results/research/issue820/graphffl_geokernel_v18_coords.npz",
        "v19_823": ROOT / "results/research/issue823/graphffl_geokernel_v19_coords.npz",
        "v9_773": ROOT / "results/research/issue773/graphffl_geokernel_coords.npz",
        "ffl_euclidean_498": ROOT / "results/research/issue498/motif_ffl_coords.npz",
    }
    report = {
        "schema": "genrec.issue826.target_compare/1",
        "v20_target": {"path": str(Path(identity["target_path"]).relative_to(ROOT)),
                       "sha256": identity["target_sha256"],
                       "content_digest": identity["target_digest"]},
        "references": {},
    }
    for name, path in refs.items():
        ref = np.load(path)
        v = np.asarray(ref["valid"], bool) & np.asarray(arrays["valid"], bool)
        report["references"][name] = {
            "path": str(path.relative_to(ROOT)),
            "procrustes_v20_vs_reference": procrustes(
                np.asarray(ref["coords"], float)[v], np.asarray(arrays["coords"], float)[v]),
            "shared_valid": int(v.sum()),
        }
    (ROOT / "results/research/issue826/TARGET_COMPARE.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "target": str(target),
        "identity": str(identity_path),
        "sidecar": str(TREE / "target_identity.json"),
        "sha256": identity["target_sha256"],
        "content_digest": identity["target_digest"],
        "valid": int(np.asarray(arrays["valid"], bool).sum()),
        "curvatures": c.tolist(),
        "weights": (c / (np.abs(c).sum() + 1e-30)).tolist(),
        "sigmas": identity["sigmas"],
        "gain": identity["gain"],
        "curvature_gain": identity["curvature_gain"],
        "negative_mass": identity["negative_mass"],
        "asymmetry": identity["asymmetry"],
        "signed_gate": identity["signed_gate"],
        "abs_weight_effective": identity["abs_weight_effective"],
        "norm_weight_effective": identity["norm_weight_effective"],
        "local_weight_effective": identity["local_weight_effective"],
        "directed": identity["directed"],
        "asymmetric_edges": identity["asymmetric_edges"],
        "motif_edges": identity["motif_edges"],
        "kernel_min": identity["kernel_min"],
        "kernel_max": identity["kernel_max"],
        "kernel_mean": identity["kernel_mean"],
        "enhanced_share": identity["enhanced_share"],
        "damped_share": identity["damped_share"],
    }, indent=2))


if __name__ == "__main__":
    main()
