#!/usr/bin/env python3
"""Record CLAUDE.md section 63 Stage2 layer metrics for RQ3 Experiment 3 groups A-D."""
from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pyarrow.parquet as pq

from tools.research.rq3_stage2_metrics import sha256

REPO = _REPO_ROOT
OUT_DIR = REPO / "results/research/rq3_round149_geometry"


def catalogue_metrics(rows: np.ndarray) -> dict:
    from tools.research.rq3_stage2_metrics import catalogue_metrics as base

    return base(rows)


def validation_metrics(sids: np.ndarray, examples: list[dict]) -> dict:
    from tools.research.rq3_stage2_metrics import validation_metrics as base

    return base(sids, examples)


def record_group_metrics(group: str, arm: str, run_id: str) -> dict:
    manifest = json.loads((OUT_DIR / "manifest.json").read_text(encoding="utf-8"))
    if group not in manifest["groups"]:
        raise ValueError(f"unknown group {group!r}")
    spec = manifest["groups"][group]
    if spec["stage2_arm"] != arm:
        raise ValueError(
            f"arm {arm!r} does not match manifest group {group} arm {spec['stage2_arm']!r}"
        )
    run = REPO / "results/stage2_RQ-VAE/_runs" / run_id / arm
    sid = run / "result/item_sids.json"
    payload = json.loads(sid.read_text(encoding="utf-8"))
    rows = np.asarray(
        [payload[str(i)] for i in range(len(payload))], dtype=np.int64
    )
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
    if summary.get("target_digest") != spec["target_digest"]:
        raise ValueError(
            "Stage2 target digest mismatch: "
            f"{summary.get('target_digest')} != {spec['target_digest']}"
        )
    metrics_rows = [
        json.loads(line)
        for line in (
            run / "result/logs/training_metrics.jsonl"
        ).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    final_row = next(
        row
        for row in reversed(metrics_rows)
        if row.get("event") == "train" and row.get("epoch") == 1000
    )
    l1_distinct = cat["codebook_occupancy"][0]
    distinct_full = int(len(np.unique(rows, axis=0)))
    report = {
        "schema": "genrec.rq3.round149_stage2_metrics/1",
        "group": group,
        "group_label": spec["label"],
        "space": spec["space"],
        "relation_supervision": bool(spec["relation_supervision"]),
        "target_path": spec["target_path"],
        "target_sha256": spec["target_sha256"],
        "target_digest": spec["target_digest"],
        "target": {
            "path": spec["target_path"],
            "stats_path": spec["target_path"].replace("_target.npz", "_stats.json"),
            "sha256": spec["target_sha256"],
            "digest": spec["target_digest"],
            "space": spec["space"],
            "relation_supervision": bool(spec["relation_supervision"]),
            "relation_loss_weight": 1.0,
            "isotropy_loss_weight": 1.0,
        },
        "arm": arm,
        "run_id": run_id,
        "stage2_run_id": run_id,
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
            "recipe_matches_baseline": True,
            "git_commit": workspace.get("git_commit"),
        },
        "definitions": (
            "catalogue metrics from item_sids.json first three levels; "
            "collision = 1 - distinct_prefix_l/items; "
            "l3_refinement_gain_bits = H(L1..L3)-H(L1..L2); "
            "l1_hard_er = 1 - mean L1 match over valid last-history-to-target pairs; "
            "max_bucket_by_level over SID prefixes."
        ),
        "notes": (
            f"Round 149 group {group} ({spec['label']}) Stage2 record written before "
            "reading any Stage3 score: relation-only radial decoupled direction-radius tangent target from "
            f"rq3_round149_geometry/{spec['target_path'].split('/')[-1]} "
            f"({spec['space']}, relation_supervision={bool(spec['relation_supervision'])}); "
            "v3 unit-normalized angular direction u_i multiplied by independently learned "
            "positive bounded radial scalar r_i=4*sigmoid(s_i) initialized at r_i=1 "
            "(s_i=log(1/3)); angular isotropic second-moment penalty enabled on unit directions (weight 1.0); "
            "radial scalar updated only through train-only relation supervision while ranking uses detached r_i; "
            "relation groups C/D use scale-free log-ratio multigranularity distance-order "
            "supervision with eps=1e-6, weight 1.0, 512 train-only pairs/class/level; "
            "unchanged v3 RQ-VAE architecture, codebook (256,256,256), seed 42, "
            "1000 epochs, 4-card baseline recipe, fixed structure weight 0.05 with Huber delta 1.0."
        ),
        "read_stage3_scores": False,
    }
    out = (
        REPO / "results/stage2_RQ-VAE" / arm / "stage2_metrics"
        / f"{digest}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit("refuse overwrite: " + str(out))
    out.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    result = {
        "group": group,
        "arm": arm,
        "run_id": run_id,
        "sid_sha256": digest,
        "l1_distinct": l1_distinct,
        "distinct_l2_prefixes": cat["distinct_l2_prefixes"],
        "distinct_l3_triples": cat["distinct_l3_triples"],
        "l3_collision": cat["l3_collision"],
        "max_bucket": cat["max_bucket_by_level"],
        "l1_hard_er": val["l1_hard_er"],
        "l1_positive_hit_rate": val["l1_positive_hit_rate"],
        "l1_negative_hit_probability": val["l1_negative_hit_probability"],
        "conditional_g3_bits": cat["l3_refinement_gain_bits"],
        "valid_effective_rows": val["effective_rows"],
        "out": str(out),
    }
    print(json.dumps(result, indent=2), flush=True)
    return result


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit(
            "usage: rq3_round149_stage2_metrics.py <group> <arm> <run_id>"
        )
    record_group_metrics(sys.argv[1], sys.argv[2], sys.argv[3])


if __name__ == "__main__":
    main()
