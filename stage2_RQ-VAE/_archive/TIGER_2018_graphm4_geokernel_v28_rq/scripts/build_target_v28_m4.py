"""Issue #906: build the graphm4 K_geo v28 target and identity (phase-2 entry).

Phase 1 does not require it; the script loads the frozen graph/calibration and
writes ``results/research/issue906/graphm4_geokernel_v28_coords.npz`` plus the
matching identity JSON consumed by ``train_rqvae.py``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "tools/research/stage2/contract.py").is_file())
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v28_rq"
sys.path.insert(0, str(TREE))

import graphcoord as GC  # noqa: E402
import geokernel_v28_m4 as K  # noqa: E402


def main() -> int:
    graph = GC.load_adjacency(ROOT.joinpath(*GC.GRAPH_REL))
    ids = np.asarray(np.load(ROOT.joinpath(*GC.ITEMS_REL)), dtype=np.int64)
    calibration = K.load_calibration()
    arrays, identity = K.build_target(graph, ids, calibration=calibration)
    target, identity_path = K.save_target(arrays, identity)
    identity = json.loads(Path(identity_path).read_text())
    print(json.dumps({
        "target": str(target),
        "identity": str(identity_path),
        "target_sha256": identity["target_sha256"],
        "target_digest": identity["target_digest"],
        "valid": identity["valid"],
        "curvatures": identity["curvatures"],
        "gain": identity["gain"],
        "cap_pos": identity["cap_pos"],
        "cap_neg": identity["cap_neg"],
        "kernel_min": identity["kernel_min"],
        "kernel_q50": identity["kernel_q50"],
        "kernel_max": identity["kernel_max"],
        "kernel_mean": identity["kernel_mean"],
        "enhanced_share": identity["enhanced_share"],
        "damped_share": identity["damped_share"],
        "median_neutral": identity["median_neutral"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
