"""Build the issue #503 joint triangle + induced open-wedge diffusion target."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
TREE = ROOT / "stage2_RQ-VAE" / "TIGER_2018_graphm3w_rq"
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import graphm3w as GM  # noqa: E402


def main() -> None:
    graph_path = ROOT.joinpath(*GM.GRAPH_REL)
    items_path = ROOT.joinpath(*GC.ITEMS_REL)
    metadata_path = ROOT.joinpath(*GC.METADATA_REL)
    train_path = ROOT / "results/stage0_build_parquet_2018/train.parquet"
    GC.verify_input(items_path, GM.ITEMS_SHA256, "item ids")
    GC.verify_input(metadata_path, GM.METADATA_SHA256, "metadata")
    GC.verify_input(train_path, GM.TRAIN_SHA256, "train")

    graph = GM.load_undirected(graph_path)
    item_ids = np.asarray(np.load(items_path, allow_pickle=False), dtype=np.int64)
    payload = GM.build_arrays(graph, item_ids, seed=GM.SEED, rank=GM.RANK)
    target_path = ROOT.joinpath(*GM.TARGET_REL)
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

    b = GM.binary_undirected(graph)
    a_tri = GM.triangle_adjacency(graph)
    a_wed = GM.wedge_adjacency(graph)
    a_union = (a_tri + a_wed).tocsr()
    a_union.setdiag(0.0)
    a_union.eliminate_zeros()
    degree = (np.asarray(a_tri.sum(axis=1)).ravel()
              + np.asarray(a_wed.sum(axis=1)).ravel())
    valid = degree > 0
    stats = {
        "schema": GM.TARGET_SCHEMA,
        "nodes": int(graph.shape[0]),
        "undirected_edges": int(b.nnz // 2),
        "triangle_edges": int(a_tri.nnz // 2),
        "wedge_edges": int(a_wed.nnz // 2),
        "union_edges": int(a_union.nnz // 2),
        "union_share_of_edges": float(a_union.nnz) / float(b.nnz),
        "triangle_weight_total": float(a_tri.sum()),
        "wedge_weight_total": float(a_wed.sum()),
        "rank": GM.RANK, "seed": GM.SEED,
        "triangle_weight": GM.TRIANGLE_WEIGHT, "wedge_weight": GM.WEDGE_WEIGHT,
        "valid_nodes": int(valid.sum()),
        "masked_nodes": int((~valid).sum()),
        "coverage": float(valid.mean()),
        "target_path": str(target_path.relative_to(ROOT)),
        "target_sha256": target_sha,
        "content_digest": str(payload["content_digest"]),
        "inputs": {
            "undirected": {"path": str(graph_path.relative_to(ROOT)), "sha256": GM.GRAPH_SHA256},
            "item_ids": {"path": str(items_path.relative_to(ROOT)), "sha256": GM.ITEMS_SHA256},
            "metadata": {"path": str(metadata_path.relative_to(ROOT)), "sha256": GM.METADATA_SHA256},
            "train": {"path": str(train_path.relative_to(ROOT)), "sha256": GM.TRAIN_SHA256},
        },
    }
    out = ROOT / "results/research/issue503/graphm3w_stats.json"
    out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("triangle_edges", "wedge_edges", "union_edges",
                                            "union_share_of_edges", "valid_nodes",
                                            "masked_nodes", "target_sha256")}, indent=1))


if __name__ == "__main__":
    main()
