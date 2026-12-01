"""Build the frozen issue #378 graph-coordinate target (no training).

Run with the Stage1/Stage3 interpreter (numpy/scipy only):

    /home/wlia0047/ar57_scratch/wenyu/genrec_env/bin/python3.10 build_targets.py

The production code lives in `results/research/issue378/build_graph_coords.py` and the candidate's
`graphcoord.py`; the derived target is written to `results/research/issue378/` and is verified by
`GraphTarget`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parents[3] / "stage2_RQ-VAE" / "TIGER_2018_graphcoord_rq"
sys.path.insert(0, str(TREE))
import graphcoord as G  # noqa: E402

TRAIN_REL = ("results", "stage0_build_parquet_2018", "train.parquet")


def main() -> None:
    root = G.repo_root()
    graph_path = root.joinpath(*G.GRAPH_REL)
    items_path = root.joinpath(*G.ITEMS_REL)
    metadata_path = root.joinpath(*G.METADATA_REL)
    train_path = root.joinpath(*TRAIN_REL)
    for path, expected, label in (
        (graph_path, G.GRAPH_SHA256, "graph"),
        (items_path, "d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d", "item ids"),
        (metadata_path, G.METADATA_SHA256, "metadata"),
        (train_path, G.TRAIN_SHA256, "train"),
    ):
        G.verify_input(path, expected, label)

    adjacency = G.load_adjacency(graph_path)
    item_ids = np.asarray(np.load(items_path, allow_pickle=False), dtype=np.int64)
    payload = G.build_arrays(adjacency, item_ids, seed=G.SEED, rank=G.RANK)
    target_path = G.save_arrays(root.joinpath(*G.TARGET_REL), payload)
    target_sha = G._sha256(target_path)

    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    meta = {
        "issue": 378,
        "schema": "genrec.issue378.graph_coords/1",
        "target": str(target_path.relative_to(root)),
        "target_sha256": target_sha,
        "content_digest": str(payload["content_digest"]),
        "seed": G.SEED,
        "rank": G.RANK,
        "second_order": G.SECOND_ORDER,
        "nodes": int(adjacency.shape[0]),
        "edges_undirected": int(adjacency.nnz // 2),
        "isolated": int((degree == 0).sum()),
        "valid": int((degree > 0).sum()),
        "coverage": float((degree > 0).mean()),
        "column_mu": payload["mu"].tolist(),
        "column_sd": payload["sd"].tolist(),
        "inputs": {
            "graph": {"path": str(graph_path.relative_to(root)), "sha256": G.GRAPH_SHA256},
            "item_ids": {"path": str(items_path.relative_to(root)),
                         "sha256": "d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d"},
            "metadata": {"path": str(metadata_path.relative_to(root)), "sha256": G.METADATA_SHA256},
            "train": {"path": str(train_path.relative_to(root)), "sha256": G.TRAIN_SHA256},
        },
        "row_recompute_tolerance": 1e-5,
    }
    meta_path = root / "results" / "research" / "issue378" / "graph_coords_meta.json"
    meta_path.write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"target": str(target_path), "sha256": target_sha,
                      "digest": meta["content_digest"], "isolated": meta["isolated"],
                      "valid": meta["valid"], "coverage": meta["coverage"]}, indent=1))


if __name__ == "__main__":
    main()
