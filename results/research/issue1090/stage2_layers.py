"""Issue #1090: SID layer record for m4 v1 (CLAUDE.md 63)."""
from __future__ import annotations
import hashlib, json
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "results/stage2_RQ-VAE/_runs/stage2_5000556deecc47f1a21013f07821771a/TIGER_2018_graphm4_v2_l3residual_rq/result"
SID = RUN / "item_sids.json"
OUT = ROOT / "results/stage2_RQ-VAE/TIGER_2018_graphm4_v2_l3residual_rq/stage2_metrics"


def load(path):
    d = json.loads(Path(path).read_text())
    keys = sorted(d, key=int)
    return np.asarray([d[k][:4] for k in keys], dtype=np.int64), keys


def layer_stats(tokens):
    n = len(tokens)
    levels, stats = [], {}
    for k in range(1, 5):
        unique = len({tuple(row[:k]) for row in tokens})
        levels.append({"level": k, "unique": unique, "collision": 1.0 - unique / n})
        stats[k] = unique
    first = [tuple(row[:1]) for row in tokens]
    second = [tuple(row[:2]) for row in tokens]
    third = [tuple(row[:3]) for row in tokens]
    occ = {
        "l1_unique": len(set(first)), "l1_max_bucket": max(Counter(first).values()),
        "l2_unique": len(set(row[1] for row in tokens)), "l2_max_bucket": max(Counter(row[1] for row in tokens).values()),
        "l3_unique": len(set(row[2] for row in tokens)), "l3_max_bucket": max(Counter(row[2] for row in tokens).values()),
    }
    return levels, stats, occ


tokens, keys = load(SID)
levels, stats, occ = layer_stats(tokens)
summary = json.loads((RUN / "graphcoord_summary.json").read_text())
sha = hashlib.sha256(SID.read_bytes()).hexdigest()
record = {
    "schema": "genrec.sid_layers/1",
    "arm": summary["arm"],
    "run_id": "stage2_5000556deecc47f1a21013f07821771a",
    "sid": {"path": str(SID), "sha256": sha},
    "stage2_run_id": "stage2_5000556deecc47f1a21013f07821771a",
    "sid_path": str(SID), "sid_sha256": sha,
    "train_input": str(ROOT / "results/stage0_build_parquet_2018/train.parquet"),
    "train_input_sha256": hashlib.sha256((ROOT / "results/stage0_build_parquet_2018/train.parquet").read_bytes()).hexdigest(),
    "items": len(tokens), "pairs": 131837,
    "l1_hard_er": None, "l1_pos_prefix_hit": None, "l1_neg_prefix_hit": None,
    "l1_distinct": stats[1], "distinct_l2_prefixes": stats[2],
    "distinct_trigrams": stats[3], "distinct_full": stats[4],
    "l3_collision": 1.0 - stats[3] / len(tokens),
    "l4_collision": 1.0 - stats[4] / len(tokens),
    "levels": levels, "occupancy": occ,
    "gate": summary.get("gate"),
    "l1_signal": summary.get("l1_signal"),
    "l3_target": summary.get("l3_target"),
    "target_digest": summary.get("target_digest"),
    "on_target_digest": summary.get("on_target_digest"),
    "on_target_l1_l2_bitwise": summary.get("on_target_l1_l2_bitwise"),
    "notes": {"l1_hard_er": "unavailable without encoder outputs; Phase 1 also null",
              "l1_prefix_hits": "diagnostic only, not measured"},
}
OUT.mkdir(parents=True, exist_ok=True)
target = OUT / (sha + ".json")
target.write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(record, indent=2))
