"""Build the issue #551 graphm3 migration target (same mechanism as #550)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
TREE = ROOT / "stage2_RQ-VAE" / "TIGER_2018_graphm3_curvdiff2_rq"
sys.path.insert(0, str(TREE))
import curvdiff as CV, graphcoord as GC, graphm3 as GM3  # noqa: E402

ITEM_IDS_FILE_SHA = "d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d"


def main():
    graph_path = ROOT.joinpath(*GC.GRAPH_REL)
    items_path = ROOT.joinpath(*GC.ITEMS_REL)
    metadata_path = ROOT.joinpath(*GC.METADATA_REL)
    train_path = ROOT / "results/stage0_build_parquet_2018/train.parquet"
    graph = GC.load_adjacency(graph_path)
    item_ids = np.asarray(np.load(items_path, allow_pickle=False), dtype=np.int64)
    GC.verify_input(items_path, ITEM_IDS_FILE_SHA, "item ids")
    GC.verify_input(metadata_path, GC.METADATA_SHA256, "metadata")
    GC.verify_input(train_path, GC.TRAIN_SHA256, "train")
    frozen = ROOT / "results/research/issue488/motif_tri_coords.npz"
    GC.verify_input(frozen, GC.TARGET_SHA256, "graphm3 target")
    with np.load(frozen, allow_pickle=False) as h:
        Y0 = np.asarray(h["coords"], dtype=np.float64)
    payload = CV.build_arrays(graph, item_ids, seed=CV.SEED, steps=CV.STEPS,
                              pairs=CV.PAIRS, anchor=CV.ANCHOR, device="cuda:0", Y0_init=Y0)
    audit = payload.pop("audit")
    target_path = ROOT.joinpath(*CV.TARGET_REL)
    GC.save_arrays(target_path, payload)
    target_sha = GC._sha256(target_path)
    for sec in ("fit", "zero_curvature_fit"):
        for k, v in list(audit[sec].items()):
            if hasattr(v, "tolist"):
                audit[sec][k] = v.tolist()
    stats = {"schema": CV.TARGET_SCHEMA, "rank": CV.RANK, "seed": CV.SEED,
             "second_order": CV.SECOND_ORDER,
             "valid_nodes": int(np.asarray(payload["valid"]).sum()),
             "masked_nodes": int(len(payload["valid"]) - np.asarray(payload["valid"]).sum()),
             "coverage": float(np.asarray(payload["valid"]).mean()),
             "target_path": str(target_path.relative_to(ROOT)), "target_sha256": target_sha,
             "content_digest": str(payload["content_digest"]),
             "curvatures": np.asarray(payload["curvatures"]).tolist(),
             "alpha": np.asarray(payload["alpha"]).tolist(),
             "log_gamma": float(payload["log_gamma"]),
             "block_scales": np.asarray(payload["block_scales"]).tolist(),
             "mu": np.asarray(payload["mu"]).tolist(),
             "sd_scalar": float(np.asarray(payload["sd"])[0]),
             "audit": audit,
             "inputs": {"graph": {"path": str(graph_path.relative_to(ROOT)), "sha256": GC.GRAPH_SHA256},
                        "item_ids": {"path": str(items_path.relative_to(ROOT)), "sha256": ITEM_IDS_FILE_SHA},
                        "metadata": {"path": str(metadata_path.relative_to(ROOT)), "sha256": GC.METADATA_SHA256},
                        "train": {"path": str(train_path.relative_to(ROOT)), "sha256": GC.TRAIN_SHA256},
                        "graphm3_target": {"path": str(frozen.relative_to(ROOT)), "sha256": GC.TARGET_SHA256}},
             "standardization": "global row mean + one isotropic scalar sd; masked rows zero"}
    out = ROOT / "results/research/issue551/curvdiff_stats.json"
    out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"target": str(target_path), "sha256": target_sha,
                      "valid": stats["valid_nodes"], "masked": stats["masked_nodes"],
                      "coverage": stats["coverage"], "curvatures": stats["curvatures"],
                      "gate": audit["gate"], "max_curvature": audit["max_curvature"],
                      "pairs": audit["pairs"], "seconds": audit["seconds"]}, indent=1))


if __name__ == "__main__":
    main()
