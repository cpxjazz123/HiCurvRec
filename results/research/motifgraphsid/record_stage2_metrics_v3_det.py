#!/usr/bin/env python3
"""Record CLAUDE.md section 63 Stage2 metrics for TIGER_2018_motifgraphsid_v3_det_rq."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np
import pyarrow.parquet as pq

from tools.research.rq3_stage2_metrics import (
    catalogue_metrics,
    sha256,
    validation_metrics,
)

ARM = "TIGER_2018_motifgraphsid_v3_det_rq"
RUN_ID = "stage2_fd3ef02ba4b44e74ac766d425fecc659"
FIXED_A_ARM = "TIGER_2018_motifgraphsid_rq3mg_A_rq"
FIXED_A_RUN_ID = "stage2_56d6cc2e81b9478e8c6f2a591f14d5ff"
TARGET_REL = "results/research/motifgraphsid/stage5_targets/v3_repeat_1/target.npz"
TARGET_SHA256 = "7300088a497177b7372c241983ca4099f9af5ac4c932922b6ec40edf7164cc39"
TARGET_DIGEST = "73083f636983daab5a411a5f780a20f23de969347d0b3b90639216e3fb339587"


def _rows(path: Path) -> np.ndarray:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return np.asarray(
        [payload[str(i)] for i in range(len(payload))], dtype=np.int64
    )


def main() -> None:
    run = REPO / "results/stage2_RQ-VAE/_runs" / RUN_ID / ARM
    sid = run / "result/item_sids.json"
    rows = _rows(sid)
    train = REPO / "results/stage0_build_parquet_2018/train.parquet"
    valid = REPO / "results/stage0_build_parquet_2018/valid.parquet"
    examples = pq.read_table(
        valid, columns=["history", "seen_history", "target"]
    ).to_pylist()
    cat = catalogue_metrics(rows)
    val = validation_metrics(rows, examples)
    digest = sha256(sid)
    workspace = json.loads((run / "workspace.json").read_text(encoding="utf-8"))
    receipt = json.loads(
        (run / "result/completion_receipt.json").read_text(encoding="utf-8")
    )
    summary = json.loads(
        (run / "result/motifgraphsid_summary.json").read_text(encoding="utf-8")
    )
    if summary.get("target_digest") != TARGET_DIGEST:
        raise ValueError(
            f"target digest mismatch: {summary.get('target_digest')} != {TARGET_DIGEST}"
        )
    if summary.get("arm") != ARM:
        raise ValueError(f"summary arm mismatch: {summary.get('arm')} != {ARM}")
    target_path = REPO / TARGET_REL
    if sha256(target_path) != TARGET_SHA256:
        raise ValueError("Stage2 canonical target file sha256 mismatch")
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
    l1_distinct = cat["codebook_occupancy"][0]
    distinct_full = int(len(np.unique(rows, axis=0)))
    fixed_a_sid = (
        REPO / "results/stage2_RQ-VAE/_runs" / FIXED_A_RUN_ID / FIXED_A_ARM
        / "result/item_sids.json"
    )
    fixed_a_rows = _rows(fixed_a_sid)
    report = {
        "schema": "genrec.motifgraphsid.v3_det.stage2_metrics/1",
        "arm": ARM,
        "run_id": RUN_ID,
        "stage2_run_id": RUN_ID,
        "sid_path": str(sid),
        "sid_sha256": digest,
        "target": {
            "path": TARGET_REL,
            "sha256": TARGET_SHA256,
            "digest": TARGET_DIGEST,
            "source": "deterministic Stage2 MCP target generation (v3, canonical A)",
        },
        "sid_matches_fixed_A": bool(np.array_equal(rows, fixed_a_rows)),
        "fixed_A": {
            "arm": FIXED_A_ARM,
            "run_id": FIXED_A_RUN_ID,
            "sid_sha256": sha256(fixed_a_sid),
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
        "l1_distinct": l1_distinct,
        "distinct_l2_prefixes": cat["distinct_l2_prefixes"],
        "distinct_l3_triples": cat["distinct_l3_triples"],
        "distinct_full": distinct_full,
        "l1_collision": 1.0 - l1_distinct / len(rows),
        "l2_collision": 1.0 - cat["distinct_l2_prefixes"] / len(rows),
        "l3_collision": cat["l3_collision"],
        "l4_collision": 1.0 - distinct_full / len(rows),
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
            "Stage3 SID record for the deterministic v3 target produced by "
            "Stage2 MCP. One 4-card 1000-epoch seed-42 RQ-VAE run; RQ-VAE "
            "mechanism and v3 tree unchanged except ARM_NAME and frozen target "
            "binding. SID was written before reading any Stage4/T5 score."
        ),
    }
    out = REPO / "results/stage2_RQ-VAE" / ARM / "stage2_metrics" / f"{digest}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit("refuse overwrite: " + str(out))
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "arm": ARM,
        "run_id": RUN_ID,
        "sid_sha256": digest,
        "sid_matches_fixed_A": report["sid_matches_fixed_A"],
        "l1_distinct": l1_distinct,
        "distinct_l2_prefixes": cat["distinct_l2_prefixes"],
        "distinct_l3_triples": cat["distinct_l3_triples"],
        "l3_collision": cat["l3_collision"],
        "l1_hard_er": val["l1_hard_er"],
        "out": str(out),
    }, indent=2))


if __name__ == "__main__":
    main()
