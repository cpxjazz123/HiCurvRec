"""Issue #955: build the graphm3 K_geo v33 target and identity."""
from __future__ import annotations

import json
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

import numpy as np
import geokernel_v36_recip as GK  # noqa: E402
from scipy import sparse  # noqa: E402


def main() -> int:
    cal = GK.load_calibration()
    graph = GK.GM3.load_forward(GK.ROOT.joinpath(*GK.GM3.FORWARD_REL))
    item_ids = tuple(int(v) for v in cal["item_ids"])
    arrays, identity = GK.build_target(graph, item_ids, calibration=cal)
    target, identity_path = GK.save_target(arrays, identity)
    ident = GK.load_identity(identity_path)
    print(json.dumps({
        "target": str(target), "identity": str(identity_path),
        "target_sha256": ident["target_sha256"], "target_digest": ident["target_digest"],
        "valid": ident["valid"], "motif_edges": ident["motif_edges"],
        "gain": ident["gain"], "weights_effective": [
            ident["abs_weight_effective"], ident["norm_weight_effective"],
            ident["local_weight_effective"]],
        "amplitude_map": ident["amplitude_map"], "score_transition": ident["score_transition"],
        "asymmetry": ident["asymmetry"], "balanced_cap": ident["balanced_cap"],
        "kernel_min": ident["kernel_min"], "kernel_q50": ident["kernel_q50"],
        "kernel_max": ident["kernel_max"], "kernel_mean": ident["kernel_mean"],
        "dynamic_range": ident["kernel_max"] / ident["kernel_min"],
        "enhanced_share": ident["enhanced_share"], "damped_share": ident["damped_share"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
