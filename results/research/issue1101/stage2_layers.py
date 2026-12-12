"""Issue #1101: SID layer payload with explicit L1 capacity fields."""
from __future__ import annotations
import json
from collections import Counter
from pathlib import Path
import numpy as np


def build_record(tokens, summary: dict, sid_path, sid_sha256: str,
                 l1_codebook_size: int, run_id: str) -> dict:
    tokens = np.asarray(tokens, dtype=np.int64)
    if tokens.ndim != 2 or tokens.shape[1] < 3:
        raise ValueError("tokens must be [items, >=3]")
    n = int(tokens.shape[0])
    if n == 0:
        raise ValueError("empty token table")
    l1_unique = len({int(row[0]) for row in tokens})
    l2_unique = len({tuple(int(v) for v in row[:2]) for row in tokens})
    l3_unique = len({tuple(int(v) for v in row[:3]) for row in tokens})
    l1_collision = 1.0 - l1_unique / n
    l1_max = int(max(Counter(int(row[0]) for row in tokens).values()))
    l2_max = int(max(Counter(int(row[1]) for row in tokens).values()))
    l3_max = int(max(Counter(int(row[2]) for row in tokens).values()))
    levels = [
        {"level": 1, "unique": l1_unique, "collision": 1.0 - l1_unique / n, "max_bucket": l1_max},
        {"level": 2, "unique": l2_unique, "collision": 1.0 - l2_unique / n, "max_bucket": l2_max},
        {"level": 3, "unique": l3_unique, "collision": 1.0 - l3_unique / n, "max_bucket": l3_max},
    ]
    record = {
        "schema": "genrec.issue1101.stage2_layers/1",
        "arm": summary.get("arm"),
        "run_id": run_id,
        "sid": {"path": str(sid_path), "sha256": sid_sha256},
        "items": n,
        "l1_codebook_size": int(l1_codebook_size),
        "l1_unique": int(l1_unique),
        "l1_collision": float(l1_collision),
        "l1_distinct": int(l1_unique),
        "distinct_l2_prefixes": int(l2_unique),
        "distinct_trigrams": int(l3_unique),
        "l3_collision": float(1.0 - l3_unique / n),
        "levels": levels,
        "occupancy": {
            "l1_unique": l1_unique, "l1_max_bucket": l1_max,
            "l2_unique": l2_unique, "l2_max_bucket": l2_max,
            "l3_unique": l3_unique, "l3_max_bucket": l3_max,
        },
    }
    return record


def main():
    root = Path(__file__).resolve().parents[3]
    print(json.dumps({"schema": "genrec.issue1101.stage2_layers/1",
                      "note": "import build_record from this module"}, indent=2))


if __name__ == "__main__":
    main()
