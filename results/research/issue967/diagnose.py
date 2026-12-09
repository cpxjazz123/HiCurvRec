"""Issue #967: v38 target/kernel comparison against v37 and the v23 reference."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(".").resolve()
OUT = ROOT / "results/research/issue967"
V38 = OUT / "graphffl_geokernel_v38_coords.npz"
V37 = ROOT / "results/research/issue962/graphffl_geokernel_v37_coords.npz"
V23 = ROOT / "results/research/issue846/graphffl_geokernel_v23_coords.npz"


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: np.asarray(data[k]) for k in ("raw", "coords", "valid", "content_digest")}


def procrustes(left, right):
    u, _, vt = np.linalg.svd(right.T @ left)
    return float(np.linalg.norm(right @ (u @ vt) - left) / np.linalg.norm(left))


def main() -> int:
    identity = json.loads((OUT / "graphffl_geokernel_v38_identity.json").read_text())
    a, b37, b23 = load(V38), load(V37), load(V23)
    mask = a["valid"].astype(bool)
    result = {
        "schema": "genrec.issue967.diagnosis/1",
        "target": {"sha256": identity["target_sha256"], "digest": identity["target_digest"],
                   "valid": int(identity["valid"]), "motif_edges": int(identity["motif_edges"]),
                   "asymmetric_edges": int(identity["asymmetric_edges"]),
                   "gain": identity["gain"]},
        "kernel": {k: identity[k] for k in
                   ("kernel_min", "kernel_q25", "kernel_q50", "kernel_q75", "kernel_max",
                    "kernel_mean", "enhanced_share", "damped_share")},
        "regime": {"asymmetry": identity["asymmetry"],
                   "score_transition": identity["score_transition"],
                   "abs_weight_effective": identity["abs_weight_effective"],
                   "norm_weight_effective": identity["norm_weight_effective"],
                   "local_weight_effective": identity["local_weight_effective"],
                   "curvature_gain": identity["curvature_gain"]},
        "comparisons": {
            "v38_vs_v37": {"shared_valid": int(mask.sum()),
                           "procrustes_residual": procrustes(a["coords"][mask].astype(np.float64),
                                                             b37["coords"][mask].astype(np.float64)),
                           "raw_max_abs_diff": float(np.abs(a["raw"].astype(np.float64)
                                                            - b37["raw"].astype(np.float64)).max()),
                           "target_sha_equal": identity["target_sha256"] == json.loads(
                               (ROOT / "results/research/issue962/graphffl_geokernel_v37_identity.json").read_text())["target_sha256"]},
            "v38_vs_v23": {"shared_valid": int(mask.sum()),
                           "procrustes_residual": procrustes(a["coords"][mask].astype(np.float64),
                                                             b23["coords"][mask].astype(np.float64))},
        },
        "l2_supervision": {"lambda2": 0.02, "gate": identity["gain"],
                           "effective_weight": 0.02 * identity["gain"],
                           "g_zero_neutral": "test_l2_gated_supervision: zero branch disconnected, total bitwise neutral"},
        "training_started": False,
    }
    result["close_condition"] = {
        "procrustes_vs_v37_zero": abs(result["comparisons"]["v38_vs_v37"]["procrustes_residual"]) < 1e-12,
        "procrustes_vs_v23_at_most_6_34e_05": result["comparisons"]["v38_vs_v23"]["procrustes_residual"] <= 6.344e-05 + 1e-12,
        "met": (result["comparisons"]["v38_vs_v37"]["target_sha_equal"]
                and result["comparisons"]["v38_vs_v23"]["procrustes_residual"] <= 6.344e-05 + 1e-12),
    }
    (OUT / "DIAGNOSIS.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["comparisons"], indent=1))
    print(json.dumps(result["close_condition"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
