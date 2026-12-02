"""Build the issue #495 de-chorded 4-ring motif spectral target (no training).

Run with the Stage1/Stage3 interpreter (numpy/scipy):

    /home/wlia0047/ar57_scratch/wenyu/genrec_env/bin/python3.10 \
        results/research/issue495/build_target.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
TREE = ROOT / "stage2_RQ-VAE" / "TIGER_2018_graphm4_rq"
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import graphm4 as GM4  # noqa: E402


def main() -> None:
    graph_path = ROOT.joinpath(*GC.GRAPH_REL)
    items_path = ROOT.joinpath(*GC.ITEMS_REL)
    metadata_path = ROOT.joinpath(*GC.METADATA_REL)
    train_path = ROOT / "results/stage0_build_parquet_2018/train.parquet"
    GC.verify_input(graph_path, GC.GRAPH_SHA256, "graph")
    GC.verify_input(items_path, "d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d", "item ids")
    GC.verify_input(metadata_path, GC.METADATA_SHA256, "metadata")
    GC.verify_input(train_path, GC.TRAIN_SHA256, "train")

    adjacency = GC.load_adjacency(graph_path)
    item_ids = np.asarray(np.load(items_path, allow_pickle=False), dtype=np.int64)
    payload = GM4.build_arrays(adjacency, item_ids, seed=GM4.SEED, rank=GM4.RANK)
    target_path = GC.save_arrays(ROOT.joinpath(*GM4.TARGET_REL), payload)
    target_sha = GC._sha256(target_path)

    stats = {
        "schema": GM4.TARGET_SCHEMA,
        **GM4.histogram(adjacency),
        "rank": GM4.RANK,
        "seed": GM4.SEED,
        "second_order": GM4.SECOND_ORDER,
        "valid_nodes": int(np.asarray(payload["valid"]).sum()),
        "masked_nodes": int(len(payload["valid"]) - np.asarray(payload["valid"]).sum()),
        "coverage": float(np.asarray(payload["valid"]).mean()),
        "target_path": str(target_path.relative_to(ROOT)),
        "target_sha256": target_sha,
        "content_digest": str(payload["content_digest"]),
        "inputs": {
            "graph": {"path": str(graph_path.relative_to(ROOT)), "sha256": GC.GRAPH_SHA256},
            "item_ids": {"path": str(items_path.relative_to(ROOT)), "sha256": "d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d"},
            "metadata": {"path": str(metadata_path.relative_to(ROOT)), "sha256": GC.METADATA_SHA256},
            "train": {"path": str(train_path.relative_to(ROOT)), "sha256": GC.TRAIN_SHA256},
        },
        "standardization": "column z-score over square-motif-valid nodes; masked rows zero",
        "row_recompute_tolerance": 1e-5,
    }
    out = ROOT / "results/research/issue495/graphm4_stats.json"
    out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"target": str(target_path), "sha256": target_sha,
                      "valid": stats["valid_nodes"], "masked": stats["masked_nodes"],
                      "motif_edges": stats["motif_edges_undirected"],
                      "motif_weight_sum": stats["motif_weight_sum"]}, indent=1))


if __name__ == "__main__":
    main()
