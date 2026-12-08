"""Issue #923: build the graphwedge K_geo v34 target and identity (phase-1 entry)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

import graphwedge as GW  # noqa: E402
import geokernel_v34_wedge as GK  # noqa: E402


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
        "rms_score": ident["rms_score"],
        "score_hat_min": ident["score_hat_min"], "score_hat_q25": ident["score_hat_q25"],
        "score_hat_q50": ident["score_hat_q50"], "score_hat_q75": ident["score_hat_q75"],
        "score_hat_max": ident["score_hat_max"],
        "kernel_min": ident["kernel_min"], "kernel_q50": ident["kernel_q50"],
        "kernel_max": ident["kernel_max"], "kernel_mean": ident["kernel_mean"],
        "dynamic_range": ident["dynamic_range"],
        "enhanced_share": ident["enhanced_share"], "damped_share": ident["damped_share"],
        "kernel_bound_lo": ident["kernel_bound_lo"], "kernel_bound_hi": ident["kernel_bound_hi"],
        "k_max": ident["k_max"], "k_max_basis": ident["k_max_basis"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
