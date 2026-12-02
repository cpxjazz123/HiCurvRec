"""Build the issue #501 induced open-wedge (P3) motif diffusion target."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
TREE = ROOT / "stage2_RQ-VAE" / "TIGER_2018_graphwedge_rq"
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import graphwedge as GW  # noqa: E402


def main() -> None:
    graph_path = ROOT.joinpath(*GW.GRAPH_REL)
    items_path = ROOT.joinpath(*GC.ITEMS_REL)
    metadata_path = ROOT.joinpath(*GC.METADATA_REL)
    train_path = ROOT / "results/stage0_build_parquet_2018/train.parquet"
    GC.verify_input(items_path, GW.ITEMS_SHA256, "item ids")
    GC.verify_input(metadata_path, GW.METADATA_SHA256, "metadata")
    GC.verify_input(train_path, GW.TRAIN_SHA256, "train")

    graph = GW.load_undirected(graph_path)
    item_ids = np.asarray(np.load(items_path, allow_pickle=False), dtype=np.int64)
    payload = GW.build_arrays(graph, item_ids, seed=GW.SEED, rank=GW.RANK)
    target_path = ROOT.joinpath(*GW.TARGET_REL)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target_path, **{key: (np.asarray(str(value)) if key in
                                  {"content_digest", "graph_sha256", "train_sha256",
                                   "items_sha256", "metadata_sha256"} else
                                  np.asarray(int(value), dtype=np.int64) if key in
                                  {"seed", "rank"} else
                                  np.asarray(float(value), dtype=np.float32) if key == "second_order" else
                                  np.asarray(value))
                             for key, value in payload.items()})
    target_sha = GC._sha256(target_path)

    b = GW.binary_undirected(graph)
    a = GW.wedge_adjacency(graph)
    degree = np.asarray(a.sum(axis=1)).ravel()
    valid = degree > 0
    weights = np.asarray(a.data, dtype=np.float64)
    stats = {
        "schema": GW.TARGET_SCHEMA,
        "nodes": int(graph.shape[0]),
        "undirected_edges": int(b.nnz // 2),
        "wedge_edges": int(a.nnz // 2),
        "wedge_share_of_edges": float(a.nnz) / float(b.nnz),
        "wedge_weight_total": float(weights.sum()),
        "wedge_weight_mean": float(weights.mean()),
        "wedge_weight_max": float(weights.max()),
        "rank": GW.RANK, "seed": GW.SEED,
        "valid_nodes": int(valid.sum()),
        "masked_nodes": int((~valid).sum()),
        "coverage": float(valid.mean()),
        "target_path": str(target_path.relative_to(ROOT)),
        "target_sha256": target_sha,
        "content_digest": str(payload["content_digest"]),
        "inputs": {
            "undirected": {"path": str(graph_path.relative_to(ROOT)), "sha256": GW.GRAPH_SHA256},
            "item_ids": {"path": str(items_path.relative_to(ROOT)), "sha256": GW.ITEMS_SHA256},
            "metadata": {"path": str(metadata_path.relative_to(ROOT)), "sha256": GW.METADATA_SHA256},
            "train": {"path": str(train_path.relative_to(ROOT)), "sha256": GW.TRAIN_SHA256},
        },
    }
    out = ROOT / "results/research/issue501/graphwedge_stats.json"
    out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("undirected_edges", "wedge_edges",
                                            "wedge_share_of_edges", "wedge_weight_mean",
                                            "valid_nodes", "masked_nodes", "target_sha256")},
                     indent=1))


if __name__ == "__main__":
    main()
