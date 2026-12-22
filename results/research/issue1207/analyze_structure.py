#!/usr/bin/env python3
"""Issue 1207 pre-Stage4 structural, fusion and SID diagnostics for G_direct_uniform vs G_uniform/G_full."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.research.continuous_relation_supervision import continuous_similarity_from_probabilities
from tools.research.rq2_multigranularity_geometry import (
    _transition_counts_from_split,
    load_hierarchy,
)
from tools.research.rq3_revision_p0_multigranularity import dense_probability_rows

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "issue1206_pre_stage4",
    ROOT / "results/research/rq2_continuous_fusion/analyze_pre_stage4.py",
)
pre = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(pre)

ARMS = {
    "G_direct_uniform": {
        "arm": "TIGER_2018_motifgraphsid_G_direct_uniform_rq",
        "target": "results/research/motifgraphsid/stage5_targets/rq2_G_direct_uniform",
        "run_id": "stage2_acc9e32d74dd47b183b75807c2ce5a10",
        "metrics": "results/stage2_RQ-VAE/TIGER_2018_motifgraphsid_G_direct_uniform_rq/stage2_metrics/f197e423917f35086fedd812bab6477c5af3aa29768147a6e5daab0cf8f3793e.json",
    },
    "G_uniform": {
        "arm": "TIGER_2018_motifgraphsid_G_uniform_rq",
        "target": "results/research/motifgraphsid/stage5_targets/rq2_G_uniform",
    },
    "G_full": {
        "arm": "TIGER_2018_motifgraphsid_G_full_rq",
        "target": "results/research/motifgraphsid/stage5_targets/rq2_G_full",
    },
}


def analyze(name: str, cfg: dict, train_h, valid_h, test_h, train_ids, train_sim, valid_ids, valid_sim) -> dict:
    manifest = json.loads((ROOT / cfg["target"] / "manifest.json").read_text())
    with np.load(ROOT / cfg["target"] / "target.npz", allow_pickle=False) as z:
        coords = np.asarray(z["coords"], dtype=np.float32)
        valid_mask = np.asarray(z["valid"], dtype=bool)
    metrics_path = ROOT / cfg["metrics"] if "metrics" in cfg else pre._metrics_path(cfg["arm"])
    metrics = json.loads(metrics_path.read_text())
    run_id = metrics["run_id"]
    sid_path = ROOT / "results/stage2_RQ-VAE/_runs" / run_id / cfg["arm"] / "result/item_sids.json"
    rows = pre._sid_rows(sid_path)
    readout = pre._readout(cfg["arm"], run_id, rows, sid_path.parent)
    readout_norm = np.linalg.norm(readout, axis=1)
    readout_unit = readout / np.maximum(readout_norm[:, None], 1e-12)
    entry = {
        "arm": cfg["arm"],
        "run_id": run_id,
        "target_path": cfg["target"] + "/target.npz",
        "target_sha256": manifest["target"]["sha256"],
        "content_digest": manifest["target"]["content_digest"],
        "valid_rows": int(valid_mask.sum()),
        "structure": {
            "effective_rank": pre._effective_rank(coords[valid_mask]),
            "train_relation": pre._pair_metrics(coords[train_ids], train_sim),
            "valid_relation": pre._pair_metrics(coords[valid_ids], valid_sim),
            "same_anchor_valid_hierarchy": pre._same_anchor_order(coords, valid_h),
            "same_anchor_test_hierarchy": pre._same_anchor_order(coords, test_h),
            "readout": {
                "norm_mean": float(readout_norm.mean()),
                "norm_max": float(readout_norm.max()),
                "effective_rank": pre._effective_rank(readout_unit),
                "train_relation": pre._pair_metrics(readout_unit[train_ids], train_sim),
                "valid_relation": pre._pair_metrics(readout_unit[valid_ids], valid_sim),
                "same_anchor_valid_hierarchy": pre._same_anchor_order(readout_unit, valid_h),
                "same_anchor_test_hierarchy": pre._same_anchor_order(readout_unit, test_h),
            },
        },
        "fusion": pre._fusion_diagnostics(manifest),
        "sid": {
            "sid_sha256": metrics["sid_sha256"],
            "sid_path": str(sid_path.relative_to(ROOT)),
            "layer_metrics": {
                "l1_distinct": metrics["l1_distinct"],
                "distinct_l2_prefixes": metrics["distinct_l2_prefixes"],
                "distinct_l3_triples": metrics["distinct_l3_triples"],
                "distinct_full": metrics["distinct_full"],
                "l1_collision": metrics["l1_collision"],
                "l2_collision": metrics["l2_collision"],
                "l3_collision": metrics["l3_collision"],
                "l4_collision": metrics["l4_collision"],
                "codebook_occupancy": metrics["codebook_occupancy"],
                "max_bucket_by_level": metrics["max_bucket_by_level"],
                "entropy_bits": pre._prefix_entropy_bits(rows),
                "conditional_g3_bits": metrics["conditional_g3_bits"],
                "l1_hard_er": metrics["l1_hard_er"],
                "l1_positive_hit_rate": metrics["l1_positive_hit_rate"],
                "l1_negative_hit_probability": metrics["l1_negative_hit_probability"],
            },
            "prefix_sharing_valid_hierarchy": pre._prefix_sharing(rows, valid_ids, valid_h),
            "prefix_sharing_test_hierarchy": pre._prefix_sharing(rows, pre._sid_rows(sid_path), test_h),
            "raw_sid_max_by_col": rows.max(axis=0).tolist(),
            "max_sid_token": int(rows.max() + 1),
            "rows": rows,
        },
    }
    return entry


def main() -> None:
    train_h = load_hierarchy(ROOT / "results/research/rq2_multigranularity_geometry/relation_train_hierarchy.npz")
    valid_h = load_hierarchy(ROOT / "results/research/rq2_multigranularity_geometry/relation_valid_hierarchy.npz")
    test_h = load_hierarchy(ROOT / "results/research/rq2_multigranularity_geometry/relation_test_hierarchy.npz")
    with np.load(ROOT / "results/research/motifgraphsid/continuous_relation_supervision/relation_continuous_similarity.npz", allow_pickle=False) as z:
        train_ids = np.asarray(z["item_ids"], dtype=np.int64)
        train_sim = np.asarray(z["similarity"], dtype=np.float32)
    counts, _support, _edge = _transition_counts_from_split("valid")
    valid_ids = np.asarray(valid_h["item_ids"], dtype=np.int64)
    valid_probs = dense_probability_rows(counts, valid_ids)
    valid_sim = continuous_similarity_from_probabilities(valid_probs)
    results = {
        "arms": {
            name: analyze(name, cfg, train_h, valid_h, test_h, train_ids, train_sim, valid_ids, valid_sim)
            for name, cfg in ARMS.items()
        }
    }
    gd_rows = results["arms"]["G_direct_uniform"]["sid"]["rows"]
    gu_rows = results["arms"]["G_uniform"]["sid"]["rows"]
    results["G_direct_uniform_vs_G_uniform"] = {
        "row_agreement": {
            f"L{level}": float(np.all(gd_rows[:, :level] == gu_rows[:, :level], axis=1).mean())
            for level in (1, 2, 3, 4)
        },
        "raw_geometry_not_comparable_if_codes_reindexed": True,
        "target_effective_rank_delta": (
            results["arms"]["G_direct_uniform"]["structure"]["effective_rank"]["effective_rank"]
            - results["arms"]["G_uniform"]["structure"]["effective_rank"]["effective_rank"]
        ),
        "valid_pearson_delta": (
            results["arms"]["G_direct_uniform"]["structure"]["valid_relation"]["pearson_target_vs_jsd"]
            - results["arms"]["G_uniform"]["structure"]["valid_relation"]["pearson_target_vs_jsd"]
        ),
        "valid_top10_overlap_delta": (
            results["arms"]["G_direct_uniform"]["structure"]["valid_relation"]["mean_neighbor_overlap_at_10_vs_jsd"]
            - results["arms"]["G_uniform"]["structure"]["valid_relation"]["mean_neighbor_overlap_at_10_vs_jsd"]
        ),
        "l3_collision_delta": (
            results["arms"]["G_direct_uniform"]["sid"]["layer_metrics"]["l3_collision"]
            - results["arms"]["G_uniform"]["sid"]["layer_metrics"]["l3_collision"]
        ),
        "l1_hard_er_delta": (
            results["arms"]["G_direct_uniform"]["sid"]["layer_metrics"]["l1_hard_er"]
            - results["arms"]["G_uniform"]["sid"]["layer_metrics"]["l1_hard_er"]
        ),
    }
    for arm in results["arms"].values():
        arm["sid"].pop("rows", None)
    out = HERE / "structure_diagnostics.json"
    out.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        name: {
            "target_effrank": data["structure"]["effective_rank"]["effective_rank"],
            "valid_pearson": data["structure"]["valid_relation"]["pearson_target_vs_jsd"],
            "valid_spearman": data["structure"]["valid_relation"]["spearman_target_vs_jsd"],
            "valid_top10": data["structure"]["valid_relation"]["mean_neighbor_overlap_at_10_vs_jsd"],
            "same_anchor_valid_joint": data["structure"]["same_anchor_valid_hierarchy"]["joint_fine_lt_coarse_lt_inter"],
            "l3_collision": data["sid"]["layer_metrics"]["l3_collision"],
            "l1_hard_er": data["sid"]["layer_metrics"]["l1_hard_er"],
            "l3_cond_bits": data["sid"]["layer_metrics"]["conditional_g3_bits"],
        }
        for name, data in results["arms"].items()
    }, indent=2))
    print(json.dumps(results["G_direct_uniform_vs_G_uniform"], indent=2))


if __name__ == "__main__":
    main()
