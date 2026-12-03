"""Build the issue #550 gradient-correct wedge diffusion target."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
TREE = ROOT / "stage2_RQ-VAE" / "TIGER_2018_graphwedge_curvdiff_rq"
sys.path.insert(0, str(TREE))
import curvdiff as CV  # noqa: E402
import graphcoord as GC  # noqa: E402
import graphwedge as GREC  # noqa: E402


def main() -> None:
    graph_path = ROOT.joinpath(*GREC.GRAPH_REL)
    items_path = ROOT.joinpath(*GC.ITEMS_REL)
    metadata_path = ROOT.joinpath(*GC.METADATA_REL)
    train_path = ROOT / "results/stage0_build_parquet_2018/train.parquet"
    graph = GREC.load_undirected(graph_path)
    item_ids = np.asarray(np.load(items_path, allow_pickle=False), dtype=np.int64)
    GC.verify_input(items_path, GREC.ITEMS_SHA256, "item ids")
    GC.verify_input(metadata_path, GREC.METADATA_SHA256, "metadata")
    GC.verify_input(train_path, GREC.TRAIN_SHA256, "train")

    frozen = ROOT / "results/research/issue501/motif_wedge_coords.npz"
    GC.verify_input(frozen, GREC.TARGET_SHA256, "graphwedge target")
    with np.load(frozen, allow_pickle=False) as handle:
        Y0 = np.asarray(handle["coords"], dtype=np.float64)

    payload = CV.build_arrays(graph, item_ids, seed=CV.SEED, steps=CV.STEPS,
                              pairs=CV.PAIRS, anchor=CV.ANCHOR, device="cuda:0",
                              Y0_init=Y0)
    audit = payload.pop("audit")
    target_path = ROOT.joinpath(*CV.TARGET_REL)
    GC.save_arrays(target_path, payload)
    target_sha = GC._sha256(target_path)

    stats = {
        "schema": CV.TARGET_SCHEMA,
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
        "mu": np.asarray(payload["mu"]).tolist(),
        "sd_scalar": float(np.asarray(payload["sd"])[0]),
        "audit": audit,
        "inputs": {
            "graph": {"path": str(graph_path.relative_to(ROOT)), "sha256": GREC.GRAPH_SHA256},
            "item_ids": {"path": str(items_path.relative_to(ROOT)), "sha256": GREC.ITEMS_SHA256},
            "metadata": {"path": str(metadata_path.relative_to(ROOT)), "sha256": GREC.METADATA_SHA256},
            "train": {"path": str(train_path.relative_to(ROOT)), "sha256": GREC.TRAIN_SHA256},
            "graphwedge_target": {"path": str(frozen.relative_to(ROOT)), "sha256": GREC.TARGET_SHA256},
        },
        "standardization": "global row mean + one isotropic scalar sd; masked rows zero",
    }
    for section in ("fit", "zero_curvature_fit"):
        for key, value in list(audit[section].items()):
            if hasattr(value, "tolist"):
                audit[section][key] = value.tolist()
    out = ROOT / "results/research/issue550/curvdiff_stats.json"
    out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"target": str(target_path), "sha256": target_sha,
                      "valid": stats["valid_nodes"], "masked": stats["masked_nodes"],
                      "coverage": stats["coverage"], "curvatures": stats["curvatures"],
                      "gate": audit["gate"], "max_curvature": audit["max_curvature"],
                      "pairs": audit["pairs"], "seconds": audit["seconds"]}, indent=1))


if __name__ == "__main__":
    main()
