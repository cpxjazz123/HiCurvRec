"""Issue #950: build the graphm3 K_geo v33 target and identity."""
from __future__ import annotations

import json
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

import numpy as np
import geokernel_v34_m3 as GK  # noqa: E402
from scipy import sparse  # noqa: E402


def main() -> int:
    cal = GK.load_calibration()
    path = GK.ROOT / "assets" / "behavior_graph_2018" / "undirected.npz"
    GK.GC.verify_input(path, GK.GC.GRAPH_SHA256, "undirected graph")
    with np.load(path, allow_pickle=False) as data:
        values = np.asarray(data["data"], dtype=np.float64)
        indices = np.asarray(data["indices"], dtype=np.int64)
        indptr = np.asarray(data["indptr"], dtype=np.int64)
        shape = tuple(int(v) for v in data["shape"])
    rows = np.repeat(np.arange(shape[0], dtype=np.int64), np.diff(indptr))
    graph = sparse.csr_matrix((values, (rows, indices)), shape=shape)
    graph.sum_duplicates(); graph.sort_indices()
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
