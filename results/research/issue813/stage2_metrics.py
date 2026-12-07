"""Issue #813 Stage2 layer record, written before reading Stage3 scores."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path("/fs04/ar57/wenyu/GeneRec")
ARM = "TIGER_2018_hidvae_rq"
sys.path.insert(0, str(REPO))
from tools.issue252.layer_metrics import catalogue_metrics, validation_metrics  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="stage2_<id>")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run = REPO / "results/stage2_RQ-VAE/_runs" / args.run / ARM / "result"
    sid = run / "item_sids.json"
    payload = json.loads(sid.read_text(encoding="utf-8"))
    rows = np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)
    train = REPO / "results/stage0_build_parquet_2018/train.parquet"
    valid = REPO / "results/stage0_build_parquet_2018/valid.parquet"
    examples = pq.read_table(valid, columns=["history", "seen_history", "target"]).to_pylist()
    cat = catalogue_metrics(rows)
    val = validation_metrics(rows, examples)
    digest = sha256(sid)
    train_end = None
    train_start = None
    for line in (run / "logs/training_metrics.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("event") == "train_end":
            train_end = row
        if row.get("event") == "train_start":
            train_start = row
    reload_path = REPO / "results/research/issue813/reload.json"
    reload = json.loads(reload_path.read_text()) if reload_path.is_file() else None
    report = {
        "schema": "genrec.sid_layers/1",
        "arm": ARM,
        "run_id": args.run,
        "sid": {"path": str(sid), "sha256": digest},
        "stage2_run_id": args.run,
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
        "entropy_bits": {
            "L1": cat["prefix_entropy_bits"][0],
            "L2": cat["prefix_entropy_bits"][1],
            "L3": cat["prefix_entropy_bits"][2],
        },
        "codebook_occupancy": cat["codebook_occupancy"],
        "trainer_final_collision": (train_end or {}).get("final_collision"),
        "trainer_unique_after_extend": (train_end or {}).get("unique_after_extend"),
        "hidvae_diagnostics": (train_end or {}).get("hidvae_diagnostics"),
        "tag_hierarchy": (train_start or {}).get("tag_hierarchy"),
        "graph_target": None,
        "source_commit": "f9036ad40de34ec8e2c4d3b6f679373a6d96d0cb",
        "source_digest": (train_start or {}).get("source_digest"),
        "reload": reload,
        "read_stage3_scores": False,
        "notes": "issue813 record written before reading Stage3 scores; no graph target",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in (
        "l1_hard_er", "l1_pos_prefix_hit", "l1_neg_prefix_hit", "l3_collision",
        "l3_refinement_gain_bits", "entropy_bits", "distinct_l2_prefixes",
        "distinct_trigrams", "sid_sha256", "trainer_final_collision", "reload")}, indent=1))
    print(out)


if __name__ == "__main__":
    main()
