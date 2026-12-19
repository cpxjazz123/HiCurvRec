#!/usr/bin/env python3
"""Write the CLAUDE.md section 63 Stage2 metric record for v92 before Stage3."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ARM = "TIGER_2018_motifgraphsid_v92_hyperbolic_rq"
RUN_ID = "stage2_37d07b3e558749db988e06b96b597b2f"
RUN = REPO / "results/stage2_RQ-VAE/_runs" / RUN_ID / ARM
SID = RUN / "result/item_sids.json"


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
    payload = json.loads(SID.read_text(encoding="utf-8"))
    rows = np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)
    train = REPO / "results/stage0_build_parquet_2018/train.parquet"
    valid = REPO / "results/stage0_build_parquet_2018/valid.parquet"
    examples = pq.read_table(
        valid, columns=["history", "seen_history", "target"]
    ).to_pylist()
    cat = catalogue_metrics(rows)
    val = validation_metrics(rows, examples)
    digest = sha256(SID)
    v92_target = HERE / "motifgraphsid_target_v92_hyperbolic.npz"
    with np.load(v92_target, allow_pickle=False) as target_data:
        stats = {
            "target_sha256": sha256(v92_target),
            "content_digest": str(target_data["content_digest"].item()),
            "coverage": float(np.asarray(target_data["valid"], dtype=bool).mean()),
        }
    workspace = json.loads((RUN / "workspace.json").read_text())
    receipt = json.loads((RUN / "result/completion_receipt.json").read_text())
    summary = json.loads((RUN / "result/motifgraphsid_summary.json").read_text())
    metrics_rows = [
        json.loads(line)
        for line in (RUN / "result/logs/training_metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]
    final_row = next(
        row for row in reversed(metrics_rows)
        if row.get("event") == "train" and row.get("epoch") == 1000
    )
    l1_distinct = cat["codebook_occupancy"][0]
    distinct_full = int(len(np.unique(rows, axis=0)))
    occupancy = [l1_distinct, cat["distinct_l2_prefixes"], cat["distinct_l3_triples"]]
    report = {
        "schema": "genrec.motifgraphsid.stage2_metrics_v92/1",
        "arm": ARM,
        "label": "MotifGraphSID_v92_hyperbolic_full_and_self_excluded_euclidean_hyperbolic_prototype_three_way_attention_reverse_consensus_mixture_v3_target_pure_huber_RQVae_readout_1000ep_4card_baseline_recipe",
        "candidate": {
            "arm": ARM,
            "mechanism": summary["mechanism"],
            "source_digest": workspace["source_digest"],
            "git_commit": receipt["git_commit"],
        },
        "run_id": RUN_ID,
        "stage2_run_id": RUN_ID,
        "sid": {"path": str(SID), "sha256": digest},
        "sid_path": str(SID),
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
        "codebook_occupancy": occupancy,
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
            "target_space": "hyperbolic_tangent",
            "target_curvature": 1.0,
            "base_target_sha256": "5ac79efa76470fbe8146664fe05c0be7727dd1572710094fe8fcb59907d541a3",
        },
        "artifacts": {
            "rqvae_best.pth_sha256": sha256(RUN / "result/rqvae_best.pth"),
            "head_sha256": sha256(RUN / "result/motifgraphsid_head.pth"),
            "target_path": str(v92_target),
            "target_sha256": stats["target_sha256"],
            "target_digest": stats["content_digest"],
            "target_coverage": stats["coverage"],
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
        "definitions": "catalogue metrics from item_sids.json first three levels; collision = 1 - distinct_prefix_l/items; l3_refinement_gain_bits = H(L1..L3)-H(L1..L2); conditional_g3_bits uses same prefix conditional entropy; l1_hard_er = 1 - mean L1 match over valid last-history-to-target pairs; l1_negative_hit_probability uses raw L1 bucket counts; max_bucket_by_level over SID prefixes.",
        "notes": "Manual section 63 record written from immutable run item_sids.json + valid.parquet before reading any Stage3 score. v92 mechanism: v3/v41 dual-geometry base (full-catalog Euclidean CE + stop-gradient Lorentz prototype CE) with fixed symmetric equal 1/3 each unit-budget mixture of v41 full-catalog Euclidean attention reverse consensus over all 9913 rows (detached per-view full-catalog softmaxes and live fused Euclidean student logits against detached candidate-table probe), v87 full-catalog-minus-self Euclidean attention reverse consensus over 9912 rows (detached per-view full-catalog softmaxes and live fused Euclidean student logits both mask anchor self candidate column to -inf), and v89 hyperbolic prototype-space attention reverse consensus over 9885 prototypes (detached per-view Lorentz prototype softmaxes vs live fused anchor Lorentz prototype student, self prototype column masked NO_SELF_LOGIT), total consistency weight 1.0; all components detach teachers/views/attention/probes and send gradients only to live fused anchor rows; candidate table zero consistency gradient; stop-gradient prototype CE boundary unchanged; no confidence weighting, no v82/v84/v85 cross/support terms and no v88 main-CE self-exclusion changes; frozen v92 unit fused target; Stage2 readout is exact v3 pure Huber structure_distillation_loss (no residual/prototype/target-consensus term), w=0.05.",
        "read_stage3_scores": False,
    }
    out = REPO / "results/stage2_RQ-VAE" / ARM / "stage2_metrics" / (digest + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit("refuse overwrite: " + str(out))
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "sid_sha256": digest,
        "l1_distinct": l1_distinct,
        "distinct_l2_prefixes": cat["distinct_l2_prefixes"],
        "distinct_l3_triples": cat["distinct_l3_triples"],
        "max_bucket": cat["max_bucket_by_level"],
        "entropy_bits": report["entropy_bits"],
        "conditional_g3_bits": report["conditional_g3_bits"],
        "l1_hard_er": report["l1_hard_er"],
        "l1_positive_hit_rate": report["l1_positive_hit_rate"],
        "l1_negative_hit_probability": report["l1_negative_hit_probability"],
        "valid_effective_rows": val["effective_rows"],
        "valid_rows": val["rows"],
        "pairs_valid": report["pairs"],
        "pairs_train": report["pairs_train"],
    }, indent=2))
    print(out)


if __name__ == "__main__":
    main()
