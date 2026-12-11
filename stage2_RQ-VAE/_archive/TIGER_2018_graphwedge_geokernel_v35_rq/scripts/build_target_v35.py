"""Issue #924: build the graphwedge K_geo v35 target and identity (phase-1 entry)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

import graphwedge as GW  # noqa: E402
import geokernel_v35_wedge as GK  # noqa: E402


def main() -> int:
    cal = GK.load_calibration()
    graph = GW.load_undirected(GK.ROOT.joinpath(*GW.GRAPH_REL))
    item_ids = tuple(int(v) for v in cal["item_ids"])
    arrays, identity = GK.build_target(graph, item_ids, calibration=cal)
    target, identity_path = GK.save_target(arrays, identity)
    ident = GK.load_identity(identity_path)
    print(json.dumps({
        "target": str(target), "identity": str(identity_path),
        "target_sha256": ident["target_sha256"],
        "target_digest": ident["target_digest"],
        "valid": ident["valid"], "motif_edges": ident["motif_edges"],
        "rms_score_positive": ident["rms_score_positive"],
        "rms_score_negative": ident["rms_score_negative"],
        "score_min": ident["score_min"], "score_q01": ident["score_q01"],
        "score_q25": ident["score_q25"], "score_q50": ident["score_q50"],
        "score_q75": ident["score_q75"], "score_q99": ident["score_q99"],
        "score_max": ident["score_max"], "score_mean": ident["score_mean"],
        "kernel_min": ident["kernel_min"], "kernel_q50": ident["kernel_q50"],
        "kernel_max": ident["kernel_max"], "kernel_mean": ident["kernel_mean"],
        "dynamic_range": ident["dynamic_range"],
        "enhanced_share": ident["enhanced_share"], "damped_share": ident["damped_share"],
        "kernel_bound_lo": ident["kernel_bound_lo"], "kernel_bound_hi": ident["kernel_bound_hi"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
