#!/usr/bin/env python3
"""Record section-63 Stage2 metrics and same-anchor diagnostics for F arm."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np
import pyarrow.parquet as pq

from tools.stage5_runtime.target_worker import (
    load_relation_supervision_pools,
    same_anchor_pair_distance_diagnostics,
)
from tools.research.rq2_multigranularity_geometry import (
    build_same_anchor_relation_pools,
    sample_same_anchor_relation_pairs,
)
from tools.research.rq3_stage2_metrics import (
    catalogue_metrics,
    sha256,
    validation_metrics,
)

ARM = "TIGER_2018_motifgraphsid_F_anchor_rq"
RUN_ID = "stage2_883a6e16bb074f268dfb84db14f72b5e"
TARGET_REL = "results/research/motifgraphsid/stage5_targets/v3_F_same_anchor/target.npz"
TARGET_SHA256 = "0c94a383a4a283d67f3626ed5f05d3e2bcb8df48849bb1ee3636c8c9679f67db"
TARGET_DIGEST = "cdf27b4f06d17e63e4871c9bef1c47976907a5cf201e841bdbdfcd12f57884aa"
CONTROL_ARM = "TIGER_2018_motifgraphsid_v3_det_rq"
CONTROL_RUN_ID = "stage2_fd3ef02ba4b44e74ac766d425fecc659"
CONTROL_SID_SHA256 = "6d4698285c6298c34a1d23407465d479ebf23139d2ffff5440df3948a5c69d3c"
CONTROL_TARGET_REL = "results/research/motifgraphsid/stage5_targets/v3_repeat_1/target.npz"
CONTROL_TARGET_SHA256 = "7300088a497177b7372c241983ca4099f9af5ac4c932922b6ec40edf7164cc39"
CONTROL_TARGET_DIGEST = "73083f636983daab5a411a5f780a20f23de969347d0b3b90639216e3fb339587"


def _rows(path: Path) -> np.ndarray:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return np.asarray(
        [payload[str(i)] for i in range(len(payload))], dtype=np.int64
    )


def _same_anchor_prefix_sharing(
    rows: np.ndarray,
    relation_item_ids: np.ndarray,
    anchor_pools: dict,
    *,
    seed: int = 42,
    per_class: int = 512,
) -> dict:
    ref = np.asarray(rows, dtype=np.int64)[
        np.asarray(relation_item_ids, dtype=np.int64)
    ]
    sampled = sample_same_anchor_relation_pairs(
        anchor_pools,
        np.random.default_rng(int(seed)),
        per_class=int(per_class),
    )
    levels = {}
    for level in sorted(sampled):
        triplet = sampled[level]
        anchor = ref[np.asarray(triplet["anchor"], dtype=np.int64)]
        level_summary = {}
        for name in ("fine", "coarse", "inter"):
            other = ref[np.asarray(triplet[name], dtype=np.int64)]
            equal = anchor == other
            level_summary[name] = {
                "same_l1": float(equal[:, 0].mean()),
                "same_l2": float(equal[:, :2].all(axis=1).mean()),
                "same_l3": float(equal[:, :3].all(axis=1).mean()),
                "same_full": float(equal[:, :4].all(axis=1).mean()),
                "n": int(len(anchor)),
            }
        levels[str(level)] = level_summary
    overall = {}
    for name in ("fine", "coarse", "inter"):
        overall[name] = {
            key: float(np.mean([
                levels[level][name][key] for level in levels
            ]))
            for key in ("same_l1", "same_l2", "same_l3", "same_full")
        }
    return {
        "sampling_mode": "same_anchor",
        "sample_seed": int(seed),
        "sample_per_class_per_level": int(per_class),
        "levels": levels,
        "overall_prefix_sharing": overall,
    }


def main() -> None:
    run = REPO / "results/stage2_RQ-VAE/_runs" / RUN_ID / ARM
    sid = run / "result/item_sids.json"
    rows = _rows(sid)
    if int(rows.shape[0]) != 9922:
        raise ValueError("unexpected SID item count")
    digest = sha256(sid)
    target_path = REPO / TARGET_REL
    control_target_path = REPO / CONTROL_TARGET_REL
    if sha256(target_path) != TARGET_SHA256:
        raise RuntimeError("F target sha256 mismatch")
    if sha256(control_target_path) != CONTROL_TARGET_SHA256:
        raise RuntimeError("control target sha256 mismatch")
    manifest = json.loads(
        target_path.with_name("manifest.json").read_text(encoding="utf-8")
    )
    if manifest["target"]["content_digest"] != TARGET_DIGEST:
        raise RuntimeError("F manifest digest mismatch")
    train = REPO / "results/stage0_build_parquet_2018/train.parquet"
    valid = REPO / "results/stage0_build_parquet_2018/valid.parquet"
    examples = pq.read_table(
        valid, columns=["history", "seen_history", "target"]
    ).to_pylist()
    cat = catalogue_metrics(rows)
    val = validation_metrics(rows, examples)
    workspace = json.loads((run / "workspace.json").read_text(encoding="utf-8"))
    receipt = json.loads(
        (run / "result/completion_receipt.json").read_text(encoding="utf-8")
    )
    summary = json.loads(
        (run / "result/motifgraphsid_summary.json").read_text(encoding="utf-8")
    )
    metrics_rows = [
        json.loads(line)
        for line in (
            run / "result/logs/training_metrics.jsonl"
        ).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    final_row = next(
        row for row in reversed(metrics_rows)
        if row.get("event") == "train" and row.get("epoch") == 1000
    )
    if summary.get("target_digest") != TARGET_DIGEST:
        raise RuntimeError("F summary target digest mismatch")
    relation = load_relation_supervision_pools(REPO)
    relation_ids = np.asarray(relation["item_ids"], dtype=np.int64)
    anchor_pools = build_same_anchor_relation_pools(
        relation["labels"],
        pool_size=int(32768),
        seed=42,
    )
    with np.load(target_path, allow_pickle=False) as z:
        f_coords = np.asarray(z["coords"], dtype=np.float32)
        f_valid = np.asarray(z["valid"], dtype=bool)
    with np.load(control_target_path, allow_pickle=False) as z:
        c_coords = np.asarray(z["coords"], dtype=np.float32)
        c_valid = np.asarray(z["valid"], dtype=bool)
    f_pair_dist = same_anchor_pair_distance_diagnostics(
        f_coords, relation_ids, anchor_pools
    )
    c_pair_dist = same_anchor_pair_distance_diagnostics(
        c_coords, relation_ids, anchor_pools
    )
    control_sid = (
        REPO / "results/stage2_RQ-VAE/_runs" / CONTROL_RUN_ID / CONTROL_ARM
        / "result/item_sids.json"
    )
    control_rows = _rows(control_sid)
    control_digest = sha256(control_sid)
    if control_digest != CONTROL_SID_SHA256:
        raise RuntimeError("control SID sha256 mismatch")
    control_cat = catalogue_metrics(control_rows)
    relation_supervision = manifest.get("relation_supervision") or {}
    report = {
        "schema": "genrec.motifgraphsid.F_same_anchor.stage2_metrics/1",
        "arm": ARM,
        "run_id": RUN_ID,
        "stage2_run_id": RUN_ID,
        "sid_path": str(sid),
        "sid_sha256": digest,
        "target": {
            "path": TARGET_REL,
            "sha256": TARGET_SHA256,
            "digest": TARGET_DIGEST,
            "geometry": "euclidean",
            "relation_supervision": True,
            "sampling_mode": "same_anchor",
            "manifest_path": str(target_path.with_name("manifest.json")),
        },
        "control": {
            "arm": CONTROL_ARM,
            "run_id": CONTROL_RUN_ID,
            "sid_sha256": control_digest,
            "target_path": CONTROL_TARGET_REL,
            "target_sha256": CONTROL_TARGET_SHA256,
            "target_digest": CONTROL_TARGET_DIGEST,
            "catalogue_l1_distinct": control_cat["codebook_occupancy"][0],
            "catalogue_distinct_l2": control_cat["distinct_l2_prefixes"],
            "catalogue_distinct_l3": control_cat["distinct_l3_triples"],
            "catalogue_l3_collision": control_cat["l3_collision"],
        },
        "train_input": str(train),
        "train_input_sha256": sha256(train),
        "valid_input": str(valid),
        "valid_input_sha256": sha256(valid),
        "items": int(len(rows)),
        "pairs": int(pq.read_metadata(valid).num_rows),
        "pairs_train": int(pq.read_metadata(train).num_rows),
        "entropy_bits": {
            "L1": cat["prefix_entropy_bits"][0],
            "L2": cat["prefix_entropy_bits"][1],
            "L3": cat["prefix_entropy_bits"][2],
        },
        "conditional_g3_bits": cat["l3_refinement_gain_bits"],
        "l3_refinement_gain_bits": cat["l3_refinement_gain_bits"],
        "l1_hard_er": val["l1_hard_er"],
        "l1_positive_hit_rate": val["l1_positive_hit_rate"],
        "l1_negative_hit_probability": val["l1_negative_hit_probability"],
        "l1_distinct": cat["codebook_occupancy"][0],
        "distinct_l2_prefixes": cat["distinct_l2_prefixes"],
        "distinct_l3_triples": cat["distinct_l3_triples"],
        "distinct_full": int(len(np.unique(rows, axis=0))),
        "l1_collision": 1.0 - cat["codebook_occupancy"][0] / len(rows),
        "l2_collision": 1.0 - cat["distinct_l2_prefixes"] / len(rows),
        "l3_collision": cat["l3_collision"],
        "l4_collision": 1.0 - len(np.unique(rows, axis=0)) / len(rows),
        "codebook_occupancy": cat["codebook_occupancy"],
        "max_bucket": cat["max_bucket_by_level"],
        "max_bucket_by_level": cat["max_bucket_by_level"],
        "validation_diagnostics": val,
        "stage2_dynamics": {
            "final_epoch": int(final_row["epoch"]),
            "final_collision": float(final_row["collision"]),
            "raw_unique": int(final_row["raw_unique"]),
            "raw_total": int(final_row["raw_total"]),
            "structure_loss": float(final_row["structure_loss"]),
            "structure_weight": float(final_row["structure_weight"]),
            "structure_coverage": float(final_row["structure_coverage"]),
            "audit_loss": float(summary["audit_loss"]),
            "audit_swap_delta": float(summary["audit_swap_delta"]),
            "checkpoint_selection": "final_epoch",
        },
        "relation_supervision": {
            **relation_supervision,
            "target_pair_distance_comparison": {
                "F_same_anchor": f_pair_dist,
                "control_same_anchor_pairs": c_pair_dist,
            },
            "target_coordinate_stats": {
                "F_valid_rows": int(f_valid.sum()),
                "control_valid_rows": int(c_valid.sum()),
            },
            "eligible_anchors_by_level": {
                str(level): int(np.unique(pool["anchor"]).size)
                for level, pool in sorted(anchor_pools.items())
            },
        },
        "sid_prefix_sharing": {
            "F_same_anchor": _same_anchor_prefix_sharing(
                rows, relation_ids, anchor_pools
            ),
            "control_next_item": _same_anchor_prefix_sharing(
                control_rows, relation_ids, anchor_pools
            ),
        },
        "artifacts": {
            "rqvae_best.pth_sha256": sha256(run / "result/rqvae_best.pth"),
            "head_sha256": sha256(run / "result/motifgraphsid_head.pth"),
        },
        "stage2_protocol": {
            "world_size": int(receipt["world_size"]),
            "batch_size_per_rank": int(receipt["batch_size_per_rank"]),
            "gradient_accumulation_steps": int(
                receipt["gradient_accumulation_steps"]
            ),
            "global_batch_size": int(receipt["global_batch_size"]),
            "last_epoch": int(receipt["last_epoch"]),
            "exit_code": int(receipt["exit_code"]),
            "source_digest": workspace["source_digest"],
            "git_commit": workspace.get("git_commit"),
            "recipe_matches_baseline": True,
        },
        "read_stage3_scores": False,
        "definitions": (
            "catalogue metrics from item_sids.json first three levels; "
            "collision = 1 - distinct_prefix_l/items; "
            "l3_refinement_gain_bits = H(L1..L3)-H(L1..L2); "
            "l1_hard_er = 1 - mean L1 match over valid "
            "last-history-to-target pairs."
        ),
        "notes": (
            "F arm Stage3 SID record written before reading any Stage4/T5 score. "
            "Target generated via Stage2 MCP spec=F from frozen canonical motif "
            "views with Euclidean same-anchor relation-only supervision "
            "(3087-item train-only support, 6500 updates); RQ-VAE training "
            "unchanged from v3 (4-card, 1000 epochs, seed 42)."
        ),
    }
    out = REPO / "results/stage2_RQ-VAE" / ARM / "stage2_metrics" / f"{digest}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit("refuse overwrite: " + str(out))
    out.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "arm": ARM,
        "run_id": RUN_ID,
        "sid_sha256": digest,
        "l1_distinct": cat["codebook_occupancy"][0],
        "distinct_l2": cat["distinct_l2_prefixes"],
        "distinct_l3": cat["distinct_l3_triples"],
        "l3_collision": cat["l3_collision"],
        "l1_hard_er": val["l1_hard_er"],
        "out": str(out),
    }, indent=2))


if __name__ == "__main__":
    main()
