"""Issue #967: build the graphffl K_geo v38 coordinate target and identity."""
from __future__ import annotations

import json
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

import geokernel_v38_ffl as K  # noqa: E402


def main() -> int:
    calibration = K.load_calibration()
    graph = K.GF.load_forward(K.ROOT.joinpath(*K.GF.FORWARD_REL))
    item_ids = tuple(int(v) for v in calibration["item_ids"])
    arrays, identity = K.build_target(graph, item_ids, calibration=calibration)
    target, identity_path = K.save_target(arrays, identity)
    record = K.load_identity(identity_path)
    print(json.dumps({
        "target": str(target), "identity": str(identity_path),
        "target_sha256": record["target_sha256"], "target_digest": record["target_digest"],
        "valid": record["valid"], "motif_edges": record["motif_edges"],
        "asymmetric_edges": record["asymmetric_edges"], "gain": record["gain"],
        "kernel_min": record["kernel_min"], "kernel_q50": record["kernel_q50"],
        "kernel_max": record["kernel_max"], "kernel_mean": record["kernel_mean"],
        "enhanced_share": record["enhanced_share"], "damped_share": record["damped_share"],
        "abs_weight_effective": record["abs_weight_effective"],
        "norm_weight_effective": record["norm_weight_effective"],
        "local_weight_effective": record["local_weight_effective"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
