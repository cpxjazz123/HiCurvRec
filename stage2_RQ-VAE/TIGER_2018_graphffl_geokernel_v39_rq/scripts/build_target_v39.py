"""Issue #971: build the graphffl K_geo v39 target and identity (beta=0.5)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

import geokernel_v39_ffl as K  # noqa: E402


def main() -> int:
    calibration = K.load_calibration()
    graph = K.GF.load_forward(K.ROOT.joinpath(*K.GF.FORWARD_REL))
    item_ids = tuple(int(v) for v in calibration["item_ids"])
    arrays, identity = K.build_target(graph, item_ids, calibration=calibration, beta=K.BETA_DAMP)
    target, identity_path = K.save_target(arrays, identity)
    record = K.load_identity(identity_path)
    print(json.dumps({
        "target": str(target), "identity": str(identity_path),
        "target_sha256": record["target_sha256"], "target_digest": record["target_digest"],
        "valid": record["valid"], "motif_edges": record["motif_edges"],
        "asymmetric_edges": record["asymmetric_edges"], "gain": record["gain"], "beta": record["beta"],
        "kernel_min": record["kernel_min"], "kernel_q50": record["kernel_q50"],
        "kernel_max": record["kernel_max"], "kernel_mean": record["kernel_mean"],
        "enhanced_share": record["enhanced_share"], "damped_share": record["damped_share"],
        "kernel_undamped_min": record["kernel_undamped_min"],
        "kernel_undamped_q50": record["kernel_undamped_q50"],
        "kernel_undamped_max": record["kernel_undamped_max"],
        "kernel_undamped_mean": record["kernel_undamped_mean"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
