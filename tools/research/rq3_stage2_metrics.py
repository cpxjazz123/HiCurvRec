#!/usr/bin/env python3
"""Record CLAUDE.md section 63 Stage2 layer metrics for the RQ3 hyperbolic arm."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "stage2_RQ-VAE").is_dir() and (candidate / "results").is_dir():
            return candidate
    raise FileNotFoundError("repository root not found")


REPO = repo_root()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def entropy(counts, total: int) -> float:
    return -math.fsum((count / total) * math.log2(count / total) for count in counts)


def catalogue_metrics(rows: np.ndarray) -> dict:
    rows = np.asarray(rows)[:, :3]
    prefixes = [Counter(map(tuple, rows[:, :level])) for level in (1, 2, 3)]
    entropies = [entropy(counts.values(), len(rows)) for counts in prefixes]
    occupancy = [len(np.unique(rows[:, level])) for level in range(3)]
    distinct_l2 = len(prefixes[1])
    distinct_l3 = len(prefixes[2])
    return {
        "distinct_l2_prefixes": distinct_l2,
        "distinct_l3_triples": distinct_l3,
        "l3_collision": 1.0 - distinct_l3 / len(rows),
        "l3_refinement_gain_bits": entropies[2] - entropies[1],
        "prefix_entropy_bits": entropies,
        "codebook_occupancy": occupancy,
        "max_bucket_by_level": [max(c.values()) for c in prefixes],
    }


def validation_metrics(sids: np.ndarray, examples: list[dict]) -> dict:
    sids = np.asarray(sids)[:, :3]
    size = len(sids)
    prefixes = [[tuple(row[:level]) for row in sids] for level in (1, 2, 3)]
    counts = [Counter(values) for values in prefixes]
    positive, negative = [0, 0, 0], [0.0, 0.0, 0.0]
    effective = empty = exhausted = total = 0
    for example in examples:
        total += 1
        history = list(example["history"])
        seen = list(example.get("seen_history", []))
        target = int(example["target"])
        if any(not 0 <= int(item) < size for item in (*history, *seen, target)):
            raise ValueError("validation item outside global catalogue")
        if not history:
            empty += 1
            continue
        anchor = int(history[-1])
        excluded = set(map(int, history)) | set(map(int, seen)) | {anchor, target}
        population = size - len(excluded)
        if not population:
            exhausted += 1
            continue
        effective += 1
        for level in range(3):
            prefix = prefixes[level][anchor]
            positive[level] += prefix == prefixes[level][target]
            remaining = counts[level][prefix] - sum(
                prefixes[level][item] == prefix for item in excluded
            )
            negative[level] += remaining / population
    positive_rates = [value / effective for value in positive]
    negative_rates = [value / effective for value in negative]
    er = 1.0 - positive_rates[0] if effective else None
    return {
        "scope": "recommendation valid last-history-to-target; exact legal uniform catalogue negatives",
        "rows": total,
        "effective_rows": effective,
        "excluded_empty_history": empty,
        "excluded_empty_negative_population": exhausted,
        "positive_hits_by_level": positive,
        "expected_negative_mass_by_level": negative,
        "positive_hit_rates_by_level": positive_rates,
        "negative_hit_probabilities_by_level": negative_rates,
        "l1_positive_hit_rate": positive_rates[0],
        "l1_negative_hit_probability": negative_rates[0],
        "l1_hard_er": er,
        "negative_sampling": False,
    }


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: rq2_stage2_metrics.py <arm> <run_id>")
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
    workspace = json.loads((run / "workspace.json").read_text())
    receipt = json.loads((run / "result/completion_receipt.json").read_text())
    summary = json.loads((run / "result/motifgraphsid_summary.json").read_text())
    metrics_rows = [
        json.loads(line)
        for line in (run / "result/logs/training_metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]
    final_row = next(
        row for row in reversed(metrics_rows)
        if row.get("event") == "train" and row.get("epoch") == 1000
    )
    l1_distinct = cat["codebook_occupancy"][0]
    distinct_full = int(len(np.unique(rows, axis=0)))
    report = {
        "schema": "genrec.rq3.hyperbolic_stage2_metrics/1",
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
            "gradient_accumulation_steps": int(receipt["gradient_accumulation_steps"]),
            "global_batch_size": int(receipt["global_batch_size"]),
            "last_epoch": int(receipt["last_epoch"]),
            "exit_code": int(receipt["exit_code"]),
            "source_digest": workspace["source_digest"],
            "recipe_matches_baseline": True,
        },
        "definitions": "catalogue metrics from item_sids.json first three levels; collision = 1 - distinct_prefix_l/items; l3_refinement_gain_bits = H(L1..L3)-H(L1..L2); l1_hard_er = 1 - mean L1 match over valid last-history-to-target pairs; max_bucket_by_level over SID prefixes.",
        "notes": "RQ3 Experiment 3 Stage2 record written before Stage3: frozen 32-d hyperbolic next-item-ranking tangent target (curvature -1 Lorentz hyperboloid, 24772 events, seed 42) supervising the unchanged v3 RQ-VAE structure readout; internal RQ-VAE/T5 configuration identical to the Euclidean v3 task-fusion arm.",
        "read_stage3_scores": False,
    }
    out = REPO / "results/stage2_RQ-VAE" / arm / "stage2_metrics" / (digest + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit("refuse overwrite: " + str(out))
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "arm": arm, "run_id": run_id, "sid_sha256": digest,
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
    }, indent=2))


if __name__ == "__main__":
    main()
