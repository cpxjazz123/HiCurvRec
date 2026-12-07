"""Issue #807 Stage2 layer record (before reading Stage3 scores)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path("/fs04/ar57/wenyu/GeneRec")
ARM = "TIGER_2018_drqcl_rq"
RUN_ID = "stage2_56cdbbd1e2be4f96bb5baf66b662bb96"
RUN = REPO / "results/stage2_RQ-VAE/_runs" / RUN_ID / ARM / "result"
SID = RUN / "item_sids.json"
sys.path.insert(0, str(REPO))
from tools.issue252.layer_metrics import catalogue_metrics, validation_metrics  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    payload = json.loads(SID.read_text(encoding="utf-8"))
    rows = np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)
    train = REPO / "results/stage0_build_parquet_2018/train.parquet"
    valid = REPO / "results/stage0_build_parquet_2018/valid.parquet"
    examples = pq.read_table(valid, columns=["history", "seen_history", "target"]).to_pylist()
    cat = catalogue_metrics(rows)
    val = validation_metrics(rows, examples)
    digest = sha256(SID)
    train_end = None
    for line in (RUN / "logs/training_metrics.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("event") == "train_end":
            train_end = row
    reload = json.loads((REPO / "results/research/issue807/reload.json").read_text())
    report = {
        "schema": "genrec.sid_layers/1",
        "arm": ARM,
        "run_id": RUN_ID,
        "sid": {"path": str(SID), "sha256": digest},
        "stage2_run_id": RUN_ID,
        "sid_path": str(SID),
        "sid_sha256": digest,
        "train_input": str(train),
        "train_input_sha256": sha256(train),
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
        "drq_diagnostics": (train_end or {}).get("drq_diagnostics"),
        "reload": reload,
        "read_stage3_scores": False,
        "notes": "issue807 manual record before reading Stage3 scores",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        key: report[key] for key in (
            "l1_hard_er", "l1_pos_prefix_hit", "l1_neg_prefix_hit", "l3_collision",
            "l3_refinement_gain_bits", "entropy_bits", "distinct_l2_prefixes",
            "distinct_trigrams", "sid_sha256", "trainer_final_collision",
            "reload",
        )
    }, indent=1))
    print(out)


if __name__ == "__main__":
    main()
