"""Issue #1153: §63 SID-layer record for the v60e Stage2 result (no training)."""
from __future__ import annotations
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUN_ID = "stage2_87a13b832eca4cce953802efa8f08898"
ARM = "TIGER_2018_graphrecip_v60_shape_rq"
RUN = ROOT / "results/stage2_RQ-VAE/_runs" / RUN_ID / ARM / "result"
SID = RUN / "item_sids.json"
OUT = ROOT / "results/stage2_RQ-VAE" / ARM / "stage2_metrics"


def load(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    keys = sorted(data, key=int)
    return [[int(value) for value in data[key]] for key in keys]


def main() -> None:
    tokens = load(SID)
    n = len(tokens)
    levels = []
    stats = {}
    for k in range(1, 5):
        unique = len({tuple(row[:k]) for row in tokens})
        levels.append({"level": k, "unique": unique, "collision": 1.0 - unique / n})
        stats[k] = unique
    first = [tuple(row[:1]) for row in tokens]
    second = [tuple(row[:2]) for row in tokens]
    third = [tuple(row[:3]) for row in tokens]
    occupancy = {
        "l1_unique": len(set(first)), "l1_max_bucket": max(Counter(first).values()),
        "l2_unique": len(set(row[1] for row in tokens)), "l2_max_bucket": max(Counter(second).values()),
        "l3_unique": len(set(row[2] for row in tokens)), "l3_max_bucket": max(Counter(third).values()),
    }
    sha = hashlib.sha256(SID.read_bytes()).hexdigest()
    train_input = ROOT / "results/stage0_build_parquet_2018/train.parquet"
    metrics = [json.loads(line) for line in (RUN / "logs/training_metrics.jsonl").read_text().splitlines() if line.strip()]
    start = next(row for row in metrics if row.get("event") == "train_start")
    last = next(row for row in reversed(metrics) if row.get("event") == "train")
    record = {
        "schema": "genrec.sid_layers/1",
        "issue": 1153,
        "arm": ARM,
        "run_id": RUN_ID,
        "sid": {"path": str(SID), "sha256": sha},
        "sid_path": str(SID),
        "sid_sha256": sha,
        "train_input": str(train_input),
        "train_input_sha256": hashlib.sha256(train_input.read_bytes()).hexdigest(),
        "items": n,
        "pairs": 131837,
        "stage2_protocol": {
            "world_size": start.get("world_size"),
            "batch_size_per_rank": start.get("batch_size_per_rank"),
            "global_batch_size": start.get("total_batch_size"),
            "epochs": start.get("epochs"),
            "seed": start.get("seed"),
            "last_epoch": last.get("epoch"),
            "direction_cos": start.get("direction_cos"),
            "collapse_min_ratio": start.get("collapse_min_ratio"),
            "last_collapse_ratio": last.get("collapse_ratio"),
            "final_collision": last.get("collision"),
        },
        "l1_hard_er": None,
        "l1_pos_prefix_hit": None,
        "l1_neg_prefix_hit": None,
        "l1_distinct": stats[1],
        "distinct_l2_prefixes": stats[2],
        "distinct_trigrams": stats[3],
        "distinct_full": stats[4],
        "l3_collision": 1.0 - stats[3] / n,
        "l4_collision": 1.0 - stats[4] / n,
        "levels": levels,
        "occupancy": occupancy,
        "l3_refinement_gain_bits": None,
        "conditional_g3_bits": None,
        "notes": {
            "l1_hard_er": "unavailable without encoder outputs; Phase 1 also null",
            "l1_prefix_hits": "diagnostic only, not measured",
            "l3_refinement_gain_bits": "not available from SID alone",
            "conditional_g3_bits": "not available from SID alone",
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / (sha + ".json")
    target.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"record": str(target), "sha256": sha, "levels": levels}, indent=1))


if __name__ == "__main__":
    main()
