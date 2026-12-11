"""Issue #919: build the graphwedge K_geo v32 target and identity (phase-1 entry)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

import graphwedge as GW  # noqa: E402
import geokernel_v32_wedge as GK  # noqa: E402


def main() -> int:
    cal = GK.load_calibration()
    graph_path = GK.ROOT.joinpath(*GW.GRAPH_REL)
    graph = GW.load_undirected(graph_path)
    item_ids = tuple(int(v) for v in cal["item_ids"])
    arrays, identity = GK.build_target(graph, item_ids, calibration=cal)
    target, identity_path = GK.save_target(arrays, identity)
    ident = GK.load_identity(identity_path)
    print(json.dumps({
        "target": str(target), "identity": str(ident),
        "target_sha256": ident["target_sha256"],
        "target_digest": ident["target_digest"],
        "valid": ident["valid"],
        "kernel_min": ident["kernel_min"], "kernel_q50": ident["kernel_q50"],
        "kernel_max": ident["kernel_max"], "kernel_mean": ident["kernel_mean"],
        "score_min": ident["score_min"], "score_q50": ident["score_q50"],
        "score_max": ident["score_max"],
        "kernel_bound_lo": ident["kernel_bound_lo"],
        "kernel_bound_hi": ident["kernel_bound_hi"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
