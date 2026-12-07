"""Issue #825 Stage2 layered record for the v2 LETTER run.

Written after Stage2 and before any Stage3 score is read (CLAUDE.md §63).
Uses the frozen issue252 layer/validation definitions; the unavailable legacy
conditional G3 is recorded as MISSING, never invented.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path("/fs04/ar57/wenyu/GeneRec")
ARM = "TIGER_2018_letter5_rq"
sys.path.insert(0, str(REPO))
from tools.issue252.layer_metrics import catalogue_metrics, validation_metrics  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="stage2_<id>")
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--source-digest", required=True)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    run_dir = REPO / "results/stage2_RQ-VAE/_runs" / args.run / ARM
    run = run_dir / "result"
    sid = run / "item_sids.json"
    payload = json.loads(sid.read_text(encoding="utf-8"))
    rows = np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)
    train = REPO / "results/stage0_build_parquet_2018/train.parquet"
    valid = REPO / "results/stage0_build_parquet_2018/valid.parquet"
    examples = pq.read_table(valid, columns=["history", "seen_history", "target"]).to_pylist()
    cat = catalogue_metrics(rows)
    val = validation_metrics(rows, examples)
    digest = sha256(sid)
    train_start = train_end = last_train = None
    for line in (run / "logs/training_metrics.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("event") == "train_start":
            train_start = row
        if row.get("event") == "train_end":
            train_end = row
        if row.get("event") == "train":
            last_train = row
    reload_path = run / "reload.json"
    reload = json.loads(reload_path.read_text()) if reload_path.is_file() else None
    report = {
        "schema": "genrec.sid_layers/1",
        "arm": ARM,
        "run_id": args.run,
        "sid": {"path": str(sid), "sha256": digest},
        "sid_path": str(sid),
        "sid_sha256": digest,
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
        "conditional_g3_bits": None,
        "conditional_g3": val.get("conditional_g3"),
        "conditional_log_enrichment_bits": val.get("conditional_log_enrichment_bits"),
        "entropy_bits": {
            "L1": cat["prefix_entropy_bits"][0],
            "L2": cat["prefix_entropy_bits"][1],
            "L3": cat["prefix_entropy_bits"][2],
        },
        "codebook_occupancy": cat["codebook_occupancy"],
        "trainer_final_collision": (train_end or {}).get("final_collision"),
        "trainer_unique_after_extend": (train_end or {}).get("unique_after_extend"),
        "train_start": {
            key: (train_start or {}).get(key)
            for key in ("epochs", "schedule_epochs", "lr_schedule",
                        "batch_size_per_rank", "total_batch_size", "lr",
                        "steps_per_epoch", "per_batch_optimizer_step", "beta",
                        "optimizer", "world_size", "config_sha256")
        },
        "dynamics": (last_train or {}).get("dynamics"),
        "last_train": {key: (last_train or {}).get(key)
                       for key in ("epoch", "loss", "recon", "quant", "collab",
                                   "div", "lr", "collision", "raw_unique")},
        "graph_target": None,
        "source_commit": args.source_commit,
        "source_digest": args.source_digest,
        "frozen_workspace": str(run_dir / "workspace.json"),
        "reload": reload,
        "read_stage3_scores": False,
        "notes": "issue825 v2 LETTER record written before reading Stage3 scores; no graph target",
    }
    out = Path(args.out) if args.out else (
        REPO / "results/stage2_RQ-VAE" / ARM / "stage2_metrics" / (digest + ".json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "l1_hard_er", "l1_pos_prefix_hit", "l1_neg_prefix_hit", "l3_collision",
        "l3_refinement_gain_bits", "entropy_bits", "distinct_l2_prefixes",
        "distinct_trigrams", "sid_sha256", "trainer_final_collision", "dynamics", "reload")},
        indent=1))
    print(out)


if __name__ == "__main__":
    main()
