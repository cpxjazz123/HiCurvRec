"""Build the #777 graphwedge K_geo v9 target and its canonical sidecar identity."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "tools/research/stage2/contract.py").is_file())
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v9_rq"
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import graphwedge as GW  # noqa: E402
import geokernel_v9_wedge as K  # noqa: E402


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
        "norm_weight": identity["norm_weight"],
        "amplitude_map": identity["amplitude_map"],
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
    print(json.dumps({
        "target": str(target),
        "identity": str(identity_path),
        "sidecar": str(TREE / "target_identity.json"),
        "sha256": identity["target_sha256"],
        "content_digest": identity["target_digest"],
        "valid": int(np.asarray(arrays["valid"]).sum()),
        "curvatures": identity["curvatures"],
        "weights": identity["weights"],
        "sigmas": identity["sigmas"],
        "gain": identity["gain"],
        "kernel_min": identity["kernel_min"],
        "kernel_max": identity["kernel_max"],
        "kernel_mean": identity["kernel_mean"],
        "enhanced_share": identity["enhanced_share"],
        "damped_share": identity["damped_share"],
    }, indent=2))


if __name__ == "__main__":
    main()
