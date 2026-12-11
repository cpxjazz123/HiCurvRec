"""Read-only CATR headroom scan; never reruns the model."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

TOP = 10
CANDIDATES = 20


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-dir", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--candidates")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    trace_dir = Path(args.trace_dir)
    with (trace_dir / "decode_trace_table.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    n = len(rows)
    top10 = sum(int(row["hit"]) for row in rows)
    ranks = [int(row["item_rank"]) for row in rows]
    payload = {"schema": "genrec.issue1049.headroom/1", "trace_dir": str(trace_dir),
               "calibration": str(args.calibration), "n_eval": n, "top10_hits": top10,
               "top20_hits": None, "rank_11_20": None, "headroom": None,
               "top20_available": False, "status": "unavailable_no_candidate_scores",
               "item_rank_max": max(ranks) if ranks else None,
               "second_segment_ready": False}
    if args.candidates:
        records = [json.loads(line) for line in Path(args.candidates).read_text(encoding="utf-8").splitlines() if line.strip()]
        top20 = 0
        in_11_20 = 0
        for record in records:
            target = record.get("target_item")
            order = [int(c["item"]) for c in record.get("candidates") or []]
            if target in order[:CANDIDATES]:
                top20 += 1
            if target in order[TOP:CANDIDATES]:
                in_11_20 += 1
        payload.update({"top20_hits": top20, "rank_11_20": in_11_20,
                        "headroom": top20 - top10, "top20_available": True,
                        "status": "measured",
                        "second_segment_ready": (top20 - top10) >= 5})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("trace_dir", "top10_hits", "top20_hits", "headroom", "status")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
