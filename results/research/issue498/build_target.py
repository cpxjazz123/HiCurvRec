"""Build the issue #498 directed FFL motif diffusion target."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
TREE = ROOT / "stage2_RQ-VAE" / "TIGER_2018_graphffl_rq"
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import graphffl as GF  # noqa: E402


def main() -> None:
    forward_path = ROOT.joinpath(*GF.FORWARD_REL)
    items_path = ROOT.joinpath(*GC.ITEMS_REL)
    metadata_path = ROOT.joinpath(*GC.METADATA_REL)
    train_path = ROOT / "results/stage0_build_parquet_2018/train.parquet"
    GC.verify_input(items_path, GF.ITEMS_SHA256, "item ids")
    GC.verify_input(metadata_path, GF.METADATA_SHA256, "metadata")
    GC.verify_input(train_path, GF.TRAIN_SHA256, "train")

    graph = GF.load_forward(forward_path)
    item_ids = np.asarray(np.load(items_path, allow_pickle=False), dtype=np.int64)
    payload = GF.build_arrays(graph, item_ids, seed=GF.SEED, rank=GF.RANK)
    target_path = ROOT.joinpath(*GF.TARGET_REL)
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

    b = GF.binary_forward(graph)
    a, w = GF.ffl_adjacency(graph)
    degree = np.asarray(a.sum(axis=1)).ravel()
    valid = degree > 0
    stats = {
        "schema": GF.TARGET_SCHEMA,
        "nodes": int(graph.shape[0]),
        "directed_edges": int(b.nnz),
        "motif_edges_undirected": int(a.nnz // 2),
        "ffl_count": float(w.sum()) / 3.0,
        "shortcut_count": float(b.multiply((b @ b).tocsr()).sum()),
        "rank": GF.RANK, "seed": GF.SEED,
        "valid_nodes": int(valid.sum()),
        "masked_nodes": int((~valid).sum()),
        "coverage": float(valid.mean()),
        "target_path": str(target_path.relative_to(ROOT)),
        "target_sha256": target_sha,
        "content_digest": str(payload["content_digest"]),
        "inputs": {
            "forward": {"path": str(forward_path.relative_to(ROOT)), "sha256": GF.FORWARD_SHA256},
            "item_ids": {"path": str(items_path.relative_to(ROOT)), "sha256": GF.ITEMS_SHA256},
            "metadata": {"path": str(metadata_path.relative_to(ROOT)), "sha256": GF.METADATA_SHA256},
            "train": {"path": str(train_path.relative_to(ROOT)), "sha256": GF.TRAIN_SHA256},
        },
    }
    out = ROOT / "results/research/issue498/graphffl_stats.json"
    out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("directed_edges", "motif_edges_undirected",
                                            "ffl_count", "shortcut_count", "valid_nodes",
                                            "masked_nodes", "target_sha256")}, indent=1))


if __name__ == "__main__":
    main()
