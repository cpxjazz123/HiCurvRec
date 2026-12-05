#!/usr/bin/env python3
"""Issue #667/#668: layered Stage2 metrics for an accepted SID run (#63).

Definitions follow tools/issue252/layer_metrics.py: exact legal uniform
catalogue negatives, no sampled assets, and the removed legacy G3 is marked
missing rather than invented.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ARM = "TIGER_2018_rot2_rq"
RUN_ID = "stage2_f5db440d732a494ca82d08e2cf6d7d05"


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if all((parent / marker).is_dir()
               for marker in ("stage2_RQ-VAE", "results", "stage1_GeneEmbedding")):
            return parent
    raise RuntimeError("cannot locate the repository root above " + str(here))


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _entropy(counts, total):
    return -math.fsum((count / total) * math.log2(count / total) for count in counts)


def catalogue_metrics(rows):
    prefixes = [Counter(map(tuple, rows[:, :level])) for level in (1, 2, 3)]
    entropies = [_entropy(counts.values(), len(rows)) for counts in prefixes]
    return {
        "items": len(rows),
        "l1_distinct": len(prefixes[0]),
        "distinct_l2_prefixes": len(prefixes[1]),
        "distinct_l3_triples": len(prefixes[2]),
        "l3_collision": 1.0 - len(prefixes[2]) / len(rows),
        "l3_refinement_gain_bits": entropies[2] - entropies[1],
        "prefix_entropy_bits": {"l1": entropies[0], "l2": entropies[1], "l3": entropies[2]},
        "codebook_occupancy": [len(np.unique(rows[:, level])) for level in range(3)],
    }


def validation_metrics(rows, examples):
    size = len(rows)
    prefixes = [[tuple(row[:level]) for row in rows] for level in (1, 2, 3)]
    counts = [Counter(values) for values in prefixes]
    positive, negative = [0, 0, 0], [0.0, 0.0, 0.0]
    effective = empty = exhausted = total = 0
    for example in examples:
        total += 1
        history, seen = list(example["history"]), list(example.get("seen_history", []))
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
                prefixes[level][item] == prefix for item in excluded)
            negative[level] += remaining / population
    positive_rates = [value / effective for value in positive] if effective else None
    negative_rates = [value / effective for value in negative] if effective else None
    er = (positive_rates[0] / negative_rates[0]
          if effective and negative_rates[0] > 0 else None)
    if effective and positive[1] and negative[1]:
        positive_survival, negative_survival = positive[2] / positive[1], negative[2] / negative[1]
        difference = positive_survival - negative_survival
        log_enrichment = (math.log2(positive_survival / negative_survival)
                          if positive_survival > 0 and negative_survival > 0 else None)
    else:
        difference = log_enrichment = None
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
        "l1_positive_hit_rate": positive_rates[0] if effective else None,
        "l1_negative_hit_probability": negative_rates[0] if effective else None,
        "l1_hard_er": er,
        "negative_sampling": False,
        "conditional_g3": {
            "status": "MISSING",
            "reason": "legacy defining implementation removed; no surviving formula, not invented",
        },
        "conditional_log_enrichment_bits": log_enrichment,
        "conditional_prefix_survival_difference": difference,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", default=ARM)
    parser.add_argument("--run-id", default=RUN_ID)
    args = parser.parse_args()
    repo = _repo_root()
    result = repo / "results/stage2_RQ-VAE/_runs" / args.run_id / args.arm / "result"
    sid_path = result / "item_sids.json"
    payload = json.loads(sid_path.read_text(encoding="utf-8"))
    ordered = [payload[str(item)] for item in range(len(payload))]
    rows = np.asarray(ordered, dtype=np.int64)[:, :3]
    catalogue = catalogue_metrics(rows)

    train_path = repo / "results/stage0_build_parquet_2018/train.parquet"
    valid_path = repo / "results/stage0_build_parquet_2018/valid.parquet"
    examples = pq.read_table(valid_path, columns=["history", "seen_history", "target"]).to_pylist()
    validation = validation_metrics(rows, examples)

    sid_sha = _sha(sid_path)
    commit = subprocess.check_output(
        ["git", "-C", str(repo), "log", "-1", "--format=%H", "--",
         "stage2_RQ-VAE/reproduce/" + args.arm], text=True).strip()
    record = {
        "schema": "genrec.sid_layers/1",
        "arm": args.arm,
        "run_id": args.run_id,
        "candidate": {"tree": "stage2_RQ-VAE/reproduce/" + ARM, "commit": commit},
        "sid": {"path": str(sid_path), "sha256": sid_sha},
        "sid_path": str(sid_path),
        "sid_sha256": sid_sha,
        "train_input": str(train_path),
        "train_input_sha256": _sha(train_path),
        "valid_input": str(valid_path),
        "valid_input_sha256": _sha(valid_path),
        "items": catalogue["items"],
        "pairs": pq.read_table(train_path, columns=["target"]).num_rows,
        "l1_hard_er": validation["l1_hard_er"],
        "l1_distinct": catalogue["l1_distinct"],
        "distinct_l2_prefixes": catalogue["distinct_l2_prefixes"],
        "distinct_l3_triples": catalogue["distinct_l3_triples"],
        "distinct_full": int(len({tuple(row) for row in rows.tolist()})),
        "l3_collision": catalogue["l3_collision"],
        "l1_pos_prefix_hit": validation["l1_positive_hit_rate"],
        "l1_neg_prefix_hit": validation["l1_negative_hit_probability"],
        "l3_refinement_gain_bits": catalogue["l3_refinement_gain_bits"],
        "conditional_g3": validation["conditional_g3"],
        "conditional_log_enrichment_bits": validation["conditional_log_enrichment_bits"],
        "conditional_prefix_survival_difference": validation["conditional_prefix_survival_difference"],
        "entropy_bits": catalogue["prefix_entropy_bits"],
        "codebook_occupancy": catalogue["codebook_occupancy"],
        "validation": validation,
        "catalogue": catalogue,
        "caliber": "three-code collision = 1 - distinct L3 triples / items; gate is < 0.40",
    }
    output = (repo / "results/stage2_RQ-VAE" / args.arm / "stage2_metrics"
              / (sid_sha + ".json"))
    output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if output.exists():
        if output.read_text() != text:
            raise SystemExit(f"refusing to overwrite {output}")
    else:
        output.write_text(text, encoding="utf-8")
    print(json.dumps({"output": str(output), "sid_sha256": sid_sha,
                      "l3_collision": catalogue["l3_collision"],
                      "l1_hard_er": validation["l1_hard_er"],
                      "l1_positive_hit_rate": validation["l1_positive_hit_rate"],
                      "conditional_log_enrichment_bits": validation["conditional_log_enrichment_bits"]},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
