"""Build the issue #545 adaptive constant-curvature motif-diffusion target.

Run with the Stage1 interpreter (numpy/scipy/torch):

    /home/wlia0047/ar57_scratch/wenyu/genrec_env/bin/python3.10 \
        results/research/issue545/build_target.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
TREE = ROOT / "stage2_RQ-VAE" / "TIGER_2018_graphm3_curvdiff_rq"
sys.path.insert(0, str(TREE))
import curvdiff as CV  # noqa: E402
import graphcoord as GC  # noqa: E402
import graphm3 as GM3  # noqa: E402


def main() -> None:
    graph_path = ROOT.joinpath(*GC.GRAPH_REL)
    items_path = ROOT.joinpath(*GC.ITEMS_REL)
    metadata_path = ROOT.joinpath(*GC.METADATA_REL)
    train_path = ROOT / "results/stage0_build_parquet_2018/train.parquet"
    GC.verify_input(graph_path, GC.GRAPH_SHA256, "graph")
    GC.verify_input(items_path, CV.ITEM_IDS_SHA256, "item ids")
    GC.verify_input(metadata_path, GC.METADATA_SHA256, "metadata")
    GC.verify_input(train_path, GC.TRAIN_SHA256, "train")

    adjacency = GC.load_adjacency(graph_path)
    item_ids = np.asarray(np.load(items_path, allow_pickle=False), dtype=np.int64)
    frozen = ROOT / "results/research/issue488/motif_tri_coords.npz"
    GC.verify_input(frozen, GC.TARGET_SHA256, "graphm3 target")
    with np.load(frozen, allow_pickle=False) as handle:
        Y0 = np.asarray(handle["coords"], dtype=np.float64)
    payload = CV.build_arrays(adjacency, item_ids, seed=CV.SEED, steps=CV.STEPS,
                              pairs=CV.PAIRS, anchor=CV.ANCHOR, device="cuda:0",
                              Y0_init=Y0)
    audit = payload.pop("audit")
    target_path = ROOT.joinpath(*CV.TARGET_REL)
    GC.save_arrays(target_path, payload)
    target_sha = GC._sha256(target_path)

    for section in ("fit", "zero_curvature_fit"):
        for key, value in list(audit[section].items()):
            if hasattr(value, "tolist"):
                audit[section][key] = value.tolist()
    stats = {
        "schema": CV.TARGET_SCHEMA,
        **GM3.histogram(adjacency),
        "rank": CV.RANK,
        "seed": CV.SEED,
        "second_order": CV.SECOND_ORDER,
        "valid_nodes": int(np.asarray(payload["valid"]).sum()),
        "masked_nodes": int(len(payload["valid"]) - np.asarray(payload["valid"]).sum()),
        "coverage": float(np.asarray(payload["valid"]).mean()),
        "target_path": str(target_path.relative_to(ROOT)),
        "target_sha256": target_sha,
        "content_digest": str(payload["content_digest"]),
        "curvatures": np.asarray(payload["curvatures"]).tolist(),
        "alpha": np.asarray(payload["alpha"]).tolist(),
        "log_gamma": float(payload["log_gamma"]),
        "block_scales": np.asarray(payload["block_scales"]).tolist(),
        "audit": audit,
        "inputs": {
            "graph": {"path": str(graph_path.relative_to(ROOT)), "sha256": GC.GRAPH_SHA256},
            "item_ids": {"path": str(items_path.relative_to(ROOT)), "sha256": CV.ITEM_IDS_SHA256},
            "metadata": {"path": str(metadata_path.relative_to(ROOT)), "sha256": GC.METADATA_SHA256},
            "train": {"path": str(train_path.relative_to(ROOT)), "sha256": GC.TRAIN_SHA256},
        },
        "standardization": "column z-score over triangle-valid nodes; masked rows zero",
    }
    out = ROOT / "results/research/issue545/curvdiff_stats.json"
    out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "target": str(target_path), "sha256": target_sha,
        "valid": stats["valid_nodes"], "masked": stats["masked_nodes"],
        "coverage": stats["coverage"], "curvatures": stats["curvatures"],
        "gate": audit["gate"], "max_curvature": audit["max_curvature"],
        "pairs": audit["pairs"], "seconds": audit["seconds"],
    }, indent=1))


if __name__ == "__main__":
    main()
