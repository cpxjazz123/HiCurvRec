#!/usr/bin/env python3
"""Persist the CLAUDE.md §63 layer record for one RQ-OPQ Stage2 generation.

The record is written before Stage3 reads any score.  It is deliberately a
separate read-only computation over the exported SID table and the frozen
train/valid parquet inputs; the trainer itself does not write this file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path("/fs04/ar57/wenyu/GeneRec")
sys.path.insert(0, str(ROOT))
from tools.issue252.layer_metrics import catalogue_metrics, validation_metrics  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True)
    parser.add_argument("--result", required=True, help="Stage2 result directory")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    result = Path(args.result).resolve()
    sid = (result / "item_sids.json").resolve()
    checkpoint = (result / "rqvae_best.pth").resolve()
    payload = json.loads(sid.read_text(encoding="utf-8"))
    rows = np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)
    train = ROOT / "results/stage0_build_parquet_2018/train.parquet"
    valid = ROOT / "results/stage0_build_parquet_2018/valid.parquet"
    examples = pq.read_table(valid, columns=["history", "seen_history", "target"]).to_pylist()
    cat = catalogue_metrics(rows)
    val = validation_metrics(rows, examples)
    digest = sha256(sid)
    out = ROOT / "results/stage2_RQ-VAE" / args.arm / "stage2_metrics" / (digest + ".json")
    report = {
        "schema": "genrec.sid_layers/1",
        "arm": args.arm,
        "run_id": args.run_id,
        "sid": {"path": str(sid), "sha256": digest},
        "stage2_run_id": args.run_id,
        "sid_path": str(sid),
        "sid_sha256": digest,
        "stage2_checkpoint": str(checkpoint),
        "stage2_checkpoint_sha256": sha256(checkpoint) if checkpoint.is_file() else None,
        "stage2_config_sha256": sha256(ROOT / "results/stage2_RQ-VAE/_runs" / args.run_id
                                        / args.arm / "src/config/train_config.json"),
        "train_input": str(train),
        "train_input_sha256": sha256(train),
        "valid_input": str(valid),
        "valid_input_sha256": sha256(valid),
        "items": len(rows),
        "pairs": int(pq.read_metadata(train).num_rows),
        "l1_hard_er": val["l1_hard_er"],
        "l1_pos_prefix_hit": val["l1_positive_hit_rate"],
        "l1_neg_prefix_hit": val["l1_negative_hit_probability"],
        "l1_distinct": cat["codebook_occupancy"][0],
        "distinct_l2_prefixes": cat["distinct_l2_prefixes"],
        "distinct_trigrams": cat["distinct_l3_triples"],
        "distinct_full": int(len(np.unique(rows, axis=0))),
        "l3_collision": cat["l3_collision"],
        "l4_collision": 0.0,
        "l3_refinement_gain_bits": cat["l3_refinement_gain_bits"],
        "conditional_g3_bits": val["conditional_g3"],
        "conditional_log_enrichment_bits": val["conditional_log_enrichment_bits"],
        "conditional_prefix_survival_difference": val["conditional_prefix_survival_difference"],
        "entropy_bits": {
            "L1": cat["prefix_entropy_bits"][0],
            "L2": cat["prefix_entropy_bits"][1],
            "L3": cat["prefix_entropy_bits"][2],
        },
        "codebook_occupancy": cat["codebook_occupancy"],
        "graph_target": None,
        "read_stage3_scores": False,
        "notes": "issue781 manual §63 record before Stage3",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2) + "\n"
    if out.exists() and out.read_text(encoding="utf-8") != text:
        raise SystemExit("refuse overwrite: " + str(out))
    out.write_text(text, encoding="utf-8")
    print(json.dumps({
        key: report[key] for key in (
            "l1_hard_er", "l1_pos_prefix_hit", "l1_neg_prefix_hit", "l3_collision",
            "l3_refinement_gain_bits", "entropy_bits", "distinct_l2_prefixes",
            "distinct_trigrams", "sid_sha256",
        )
    }, indent=1))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
