"""Apply CATR to cached Stage3 candidates without rerunning the model.

The archived Phase 1 traces do not retain candidate items/scores; in that case
this script keeps the original top-10 and reports ``unavailable_no_candidate_scores``.
A candidate file must be JSONL with records::

    {"query_item": int, "target_item": int,
     "candidates": [{"item": int, "score": float}, ...]}
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import catr

TOP = 10


def load_calibration(path: Path):
    with np.load(path, allow_pickle=False) as z:
        raw = np.asarray(z["raw"], dtype=np.float64)
        c = np.asarray(z["curvatures"], dtype=np.float64).reshape(-1)
        item_ids = np.asarray(z["item_ids"], dtype=np.int64) if "item_ids" in z.files else np.arange(len(raw))
    return raw, c, {int(item): row for row, item in enumerate(item_ids)}


def load_records(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_hits(trace_dir: Path):
    table = trace_dir / "decode_trace_table.csv"
    if not table.is_file():
        return None
    with table.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return sum(int(row["hit"]) for row in rows), len(rows)


def rerank_records(records, calibration):
    raw, curvatures, index = calibration
    reranked = []
    for record in records:
        candidates = record.get("candidates") or []
        candidates = [(int(c["item"]), float(c["score"])) for c in candidates if int(c["item"]) in index]
        query_item = record.get("query_item")
        if not candidates or query_item is None or int(query_item) not in index:
            reranked.append({"target_item": record.get("target_item"), "ranked": [item for item, _ in candidates][:TOP],
                             "status": "unavailable_no_candidate_scores"})
            continue
        order = catr.rerank(candidates, raw[index[int(query_item)]], raw, curvatures)
        reranked.append({"target_item": record.get("target_item"), "ranked": [item for item, _ in order][:TOP],
                         "status": "reranked"})
    return reranked


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-dir", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--candidates")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    trace_dir = Path(args.trace_dir)
    calibration = load_calibration(Path(args.calibration))
    observed = read_hits(trace_dir)
    original = None if observed is None else observed[0] / observed[1]
    payload = {"schema": "genrec.issue1049.rerank/1", "trace_dir": str(trace_dir),
               "calibration": str(args.calibration),
               "original_test_recall@10": original, "reranked_test_recall@10": None,
               "status": "unavailable_no_candidate_scores", "n_reranked": 0, "n_records": 0}
    if args.candidates:
        records = load_records(Path(args.candidates))
        ranked = rerank_records(records, calibration)
        hits = sum(1 for record in ranked if record["target_item"] in record["ranked"])
        payload.update({"reranked_test_recall@10": hits / max(1, len(ranked)),
                        "status": "reranked", "n_records": len(ranked),
                        "n_reranked": sum(1 for record in ranked if record["status"] == "reranked")})
        payload["reranked"] = ranked
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("status", "n_records", "n_reranked", "original_test_recall@10", "reranked_test_recall@10")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
