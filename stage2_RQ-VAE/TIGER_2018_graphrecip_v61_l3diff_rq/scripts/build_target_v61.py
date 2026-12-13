"""Build the issue #1161 target from the frozen Phase-1 target and graph."""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))

import graphrecip as GR
import v61_l3diff as L3
import v61_target as T


def main() -> None:
    phase1 = ROOT / "results/research/issue956/graphrecip_k64_base_coords.npz"
    with np.load(phase1, allow_pickle=False) as data:
        t0 = np.asarray(data["coords"], dtype=np.float64)
        valid = np.asarray(data["valid"], dtype=np.uint8)
        item_ids = np.asarray(data["item_ids"], dtype=np.int64)
    graph = GR.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz")
    adjacency = GR.reciprocal_adjacency(graph)
    result = L3.build_target(adjacency, t0)
    payload, identity = T.payload_from_diffusion(result, valid, item_ids)
    target_path = ROOT.joinpath(*T.TARGET_REL)
    identity_path = ROOT.joinpath(*T.IDENTITY_REL)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    identity_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target_path, **payload)
    identity.update({
        "target_path": str(target_path),
        "target_sha256": T._sha_file(target_path),
        "phase1_target": str(phase1),
        "phase1_target_sha256": T._sha_file(phase1),
        "graph": "assets/behavior_graph_2018/forward.npz",
        "graph_sha256": T._sha_file(ROOT / "assets/behavior_graph_2018/forward.npz"),
        "schema": T.SCHEMA,
        "training": False,
        "stage2": False,
        "stage3": False,
    })
    identity_path.write_text(json.dumps(identity, indent=2) + "\n")
    print(json.dumps(identity, indent=2))


if __name__ == "__main__":
    main()
