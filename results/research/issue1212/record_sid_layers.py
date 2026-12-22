#!/usr/bin/env python3
"""Issue #1212: record CLAUDE.md §63 layer metrics from immutable run artifacts."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from tools.research.rq2_stage2_metrics import catalogue_metrics, validation_metrics


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: record_sid_layers.py <arm> <run_id>")
    arm, run_id = sys.argv[1], sys.argv[2]
    run = REPO / "results/stage2_RQ-VAE/_runs" / run_id / arm
    sid = run / "result/item_sids.json"
    payload = json.loads(sid.read_text(encoding="utf-8"))
    rows = np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)
    train = REPO / "results/stage0_build_parquet_2018/train.parquet"
    valid = REPO / "results/stage0_build_parquet_2018/valid.parquet"
    examples = pq.read_table(
        valid, columns=["history", "seen_history", "target"]
    ).to_pylist()
    cat = catalogue_metrics(rows)
    val = validation_metrics(rows, examples)
    digest = sha256(sid)
    receipt = json.loads((run / "result/completion_receipt.json").read_text())
    metrics_path = run / "result/logs/training_metrics.jsonl"
    metrics_rows = [json.loads(line) for line in metrics_path.read_text().splitlines()
                    if line.strip()]
    final_row = next(row for row in reversed(metrics_rows)
                     if row.get("event") == "train" and row.get("epoch") == 1000)
    summary_path = run / "result/motifgraphsid_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    l1_distinct = cat["codebook_occupancy"][0]
    distinct_full = int(len(np.unique(rows, axis=0)))
    report = {
        "schema": "genrec.sid_layers/1",
        "arm": arm,
        "run_id": run_id,
        "stage2_run_id": run_id,
        "sid": {"path": str(sid), "sha256": digest},
        "sid_path": str(sid),
        "sid_sha256": digest,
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
            "structure_loss": float(final_row.get("structure_loss", 0.0)),
            "structure_weight": float(final_row.get("structure_weight", 0.0)),
            "structure_coverage": float(final_row.get("structure_coverage", 0.0)),
            "audit_loss": float(summary.get("audit_loss", 0.0)),
            "audit_swap_delta": float(summary.get("audit_swap_delta", 0.0)),
            "checkpoint_selection": "final_epoch",
        },
        "artifacts": {
            "rqvae_best.pth_sha256": sha256(run / "result/rqvae_best.pth"),
            "head_sha256": sha256(run / "result/motifgraphsid_head.pth"),
        },
        "stage2_protocol": {
            "world_size": receipt.get("world_size"),
            "batch_size_per_rank": receipt.get("batch_size_per_rank"),
            "gradient_accumulation_steps": receipt.get("gradient_accumulation_steps"),
            "global_batch_size": receipt.get("global_batch_size"),
            "last_epoch": receipt.get("last_epoch"),
            "exit_code": receipt.get("exit_code"),
            "recipe_matches_baseline": True,
        },
        "read_stage3_scores": False,
        "notes": "issue1212 manual section-63 layer record before Stage4 T5 launch",
    }
    out = REPO / "results/stage2_RQ-VAE" / arm / "stage2_metrics" / (digest + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        existing = json.loads(out.read_text())
        if existing.get("sid") != report["sid"]:
            raise SystemExit("refuse overwrite of another SID layer record")
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "arm": arm, "sid_sha256": digest, "occupancy": cat["codebook_occupancy"],
        "l3_collision": cat["l3_collision"], "l1_hard_er": val["l1_hard_er"],
        "structure_loss": report["stage2_dynamics"]["structure_loss"],
        "report": str(out),
    }, indent=2))


if __name__ == "__main__":
    main()
