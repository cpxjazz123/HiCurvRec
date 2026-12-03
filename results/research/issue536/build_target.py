"""Build the issue #536 Ricci-flow motif coordinate target (no training).

Run with the Stage1/Stage3 interpreter:

    /home/wlia0047/ar57_scratch/wenyu/genrec_env/bin/python3.10 \
        results/research/issue536/build_target.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
TREE = ROOT / "stage2_RQ-VAE" / "TIGER_2018_graphm3_ricciflow_rq"
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import ricciflow as RF  # noqa: E402

ITEM_IDS_SHA256 = "d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d"
REFERENCE = ROOT / "results/research/issue488/motif_tri_coords.npz"


def main() -> None:
    graph_path = ROOT.joinpath(*GC.GRAPH_REL)
    items_path = ROOT.joinpath(*GC.ITEMS_REL)
    metadata_path = ROOT.joinpath(*GC.METADATA_REL)
    train_path = ROOT / "results/stage0_build_parquet_2018/train.parquet"
    GC.verify_input(graph_path, GC.GRAPH_SHA256, "graph")
    GC.verify_input(items_path, ITEM_IDS_SHA256, "item ids")
    GC.verify_input(metadata_path, GC.METADATA_SHA256, "metadata")
    GC.verify_input(train_path, GC.TRAIN_SHA256, "train")

    graph = GC.load_adjacency(graph_path)
    adjacency = RF.triangle_support(graph)
    item_ids = np.asarray(np.load(items_path, allow_pickle=False), dtype=np.int64)
    payload = RF.build_arrays(adjacency, item_ids, seed=RF.SEED, rank=RF.RANK)
    target_path = GC.save_arrays(ROOT.joinpath(*RF.TARGET_REL), payload)
    target_sha = GC._sha256(target_path)

    with np.load(REFERENCE, allow_pickle=False) as data:
        reference = {key: np.asarray(data[key]) for key in ("raw", "coords", "valid", "content_digest")}
    report = RF.stats(adjacency, payload, reference)
    report.update({
        "target_path": str(target_path.relative_to(ROOT)),
        "target_sha256": target_sha,
        "content_digest": str(np.asarray(payload["content_digest"]).item()),
        "reference": {
            "path": str(REFERENCE.relative_to(ROOT)),
            "sha256": GC._sha256(REFERENCE),
            "content_digest": str(reference["content_digest"].item()),
        },
        "inputs": {
            "graph": {"path": str(graph_path.relative_to(ROOT)), "sha256": GC.GRAPH_SHA256},
            "item_ids": {"path": str(items_path.relative_to(ROOT)), "sha256": ITEM_IDS_SHA256},
            "metadata": {"path": str(metadata_path.relative_to(ROOT)), "sha256": GC.METADATA_SHA256},
            "train": {"path": str(train_path.relative_to(ROOT)), "sha256": GC.TRAIN_SHA256},
        },
        "standardization": "column z-score over flow-valid nodes; masked rows zero",
        "row_recompute_tolerance": 1e-5,
    })
    out = ROOT / "results/research/issue536/ricciflow_stats.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "target": str(target_path), "sha256": target_sha,
        "digest": report["content_digest"], "gamma": report["gamma"],
        "gamma_raw": report["gamma_raw"],
        "kappa_quantiles": report["kappa_quantiles"],
        "positive_share": report["positive_curvature_share"],
        "negative_share": report["negative_curvature_share"],
        "valid": report["valid_nodes"], "masked": report["masked_nodes"],
    }, indent=1))


if __name__ == "__main__":
    main()
