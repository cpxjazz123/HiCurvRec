"""Build the issue #496 joint triangle + 4-ring motif diffusion target."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
TREE = ROOT / "stage2_RQ-VAE" / "TIGER_2018_graphm34_rq"
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import graphm34 as GM  # noqa: E402

ITEMS_SHA = "d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d"


def main() -> None:
    graph_path = ROOT.joinpath(*GC.GRAPH_REL)
    items_path = ROOT.joinpath(*GC.ITEMS_REL)
    metadata_path = ROOT.joinpath(*GC.METADATA_REL)
    train_path = ROOT / "results/stage0_build_parquet_2018/train.parquet"
    GC.verify_input(graph_path, GC.GRAPH_SHA256, "graph")
    GC.verify_input(items_path, ITEMS_SHA, "item ids")
    GC.verify_input(metadata_path, GC.METADATA_SHA256, "metadata")
    GC.verify_input(train_path, GC.TRAIN_SHA256, "train")

    adjacency = GC.load_adjacency(graph_path)
    item_ids = np.asarray(np.load(items_path, allow_pickle=False), dtype=np.int64)
    payload = GM.build_arrays(adjacency, item_ids, seed=GM.SEED, rank=GM.RANK)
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

    tri = GM.triangle_adjacency(adjacency)
    sq = GM.square_motif_adjacency(adjacency)
    d_tri = np.asarray(tri.sum(axis=1)).ravel()
    d_sq = np.asarray(sq.sum(axis=1)).ravel()
    valid = (d_tri > 0) | (d_sq > 0)
    stats = {
        "schema": GM.TARGET_SCHEMA,
        "nodes": int(adjacency.shape[0]),
        "edges_undirected": int(GM.binary_adjacency(adjacency).nnz // 2),
        "tri_edges_undirected": int(tri.nnz // 2),
        "triangles": int(round(float(tri.sum()) / 6.0)),
        "sq_edges_undirected": int(sq.nnz // 2),
        "sq_weight_sum": float(sq.sum()),
        "weights": {"triangle": GM.W_TRIANGLE, "square": GM.W_SQUARE},
        "rank": GM.RANK, "seed": GM.SEED, "topk": GM.TOPK, "min_common": GM.MIN_COMMON,
        "tri_zero": int((d_tri == 0).sum()),
        "sq_zero": int((d_sq == 0).sum()),
        "valid_nodes": int(valid.sum()),
        "masked_nodes": int((~valid).sum()),
        "coverage": float(valid.mean()),
        "target_path": str(target_path.relative_to(ROOT)),
        "target_sha256": target_sha,
        "content_digest": str(payload["content_digest"]),
        "inputs": {
            "graph": {"path": str(graph_path.relative_to(ROOT)), "sha256": GC.GRAPH_SHA256},
            "item_ids": {"path": str(items_path.relative_to(ROOT)), "sha256": ITEMS_SHA},
            "metadata": {"path": str(metadata_path.relative_to(ROOT)), "sha256": GC.METADATA_SHA256},
            "train": {"path": str(train_path.relative_to(ROOT)), "sha256": GC.TRAIN_SHA256},
        },
    }
    out = ROOT / "results/research/issue496/graphm34_stats.json"
    out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("target_sha256", "content_digest", "valid_nodes",
                                            "masked_nodes", "tri_zero", "sq_zero")}, indent=1))


if __name__ == "__main__":
    main()
