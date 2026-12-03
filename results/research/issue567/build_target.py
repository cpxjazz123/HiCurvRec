"""Build the Issue #567 multi-scale curvature-adapted geodesic kernel target."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

TREE = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(TREE / "stage2_RQ-VAE/TIGER_2018_graphwedge_mscurvkernel_rq"))
import curvkernel as CK
import graphcoord as GC
import graphwedge as GW


def main() -> None:
    graph = GW.load_undirected(CK.repo_root().joinpath(*GW.GRAPH_REL))
    item_ids = np.load(CK.repo_root().joinpath(*GC.ITEMS_REL))
    calibration = CK.load_calibration()
    arrays, identity = CK.build_target(graph, item_ids, calibration=calibration)
    target, identity_path = CK.save_target(arrays, identity)
    print(json.dumps({
        "target": str(target),
        "target_sha256": CK._sha256(target),
        "identity": str(identity_path),
        "content_digest": str(arrays["content_digest"]),
        "valid": int(np.asarray(arrays["valid"]).sum()),
        "curvatures": calibration["curvatures"].tolist(),
        "tau": identity["tau"],
        "sigma_fine": identity["sigma_fine"],
        "sigma_coarse": identity["sigma_coarse"],
        "kernel_weight_min": identity["kernel_weight_min"],
        "kernel_weight_max": identity["kernel_weight_max"],
        "kernel_weight_mean": identity["kernel_weight_mean"],
        "motif_edges": identity["motif_edges"],
    }, indent=2))


if __name__ == "__main__":
    main()
