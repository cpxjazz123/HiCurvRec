"""Merge existing same-run decode-trace shards; never loads or runs a model."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "results/research/issue139"))
from decode_trace import load_archived_predictions, sha, write_trace_from_shards  # noqa: E402


def fail(generation: Path, message: str) -> int:
    receipt = {"schema": "genrec.issue415.merge/1", "status": "failed",
               "generation": str(generation), "error": message}
    (generation / "merge_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(message, file=sys.stderr)
    return 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("arm")
    parser.add_argument("--generation", required=True)
    args = parser.parse_args()
    generation = (REPO / args.generation).resolve() if not Path(args.generation).is_absolute() else Path(args.generation)
    shard_dir = generation / "decode_trace_shards"
    final_path = generation / "test_final.json"
    if not final_path.is_file():
        return fail(generation, "missing test_final.json")
    final = json.loads(final_path.read_text())
    shards = sorted(shard_dir.glob("rank*.npz"))
    names = [path.name for path in shards]
    if names != ["rank0.npz", "rank1.npz", "rank2.npz", "rank3.npz"]:
        return fail(generation, "decode-trace shards are not exactly rank0..rank3: " + repr(names))
    global_rows = []
    for path in shards:
        with np.load(path) as data:
            rows = np.asarray(data["global_row"], dtype=np.int64)
        if len(np.unique(rows)) != len(rows):
            return fail(generation, "duplicate global_row inside " + path.name)
        global_rows.extend(rows.tolist())
    if len(global_rows) != len(set(global_rows)):
        return fail(generation, "duplicate global_row across rank shards")
    predictions = load_archived_predictions(generation)
    if len(predictions) != int(final["n_eval"]):
        return fail(generation, "predictions row count disagrees with test_final n_eval")
    if sorted(int(row["global_row"]) for row in predictions) != sorted(global_rows):
        return fail(generation, "prediction rows and trace shards differ")
    sid = REPO / final["sid_path"] if not Path(final["sid_path"]).is_absolute() else Path(final["sid_path"])
    if not sid.is_file() or sha(sid) != final["sid_sha256"]:
        return fail(generation, "SID sha256 does not match test_final")
    checkpoint = Path(final["best_checkpoint"])
    if not checkpoint.is_file():
        return fail(generation, "missing checkpoint")
    checkpoint_sha = sha(checkpoint)
    prediction_checkpoints = {row.get("checkpoint_sha256") for row in predictions}
    if prediction_checkpoints != {checkpoint_sha}:
        return fail(generation, "mixed or missing checkpoint identity in predictions")
    try:
        output = write_trace_from_shards(
            generation, arm=args.arm, checkpoint=checkpoint,
            config=final.get("stage3_input_config", {}), trace_dir=shard_dir)
    except SystemExit as exc:
        return fail(generation, str(exc))
    summary = json.loads(str(np.load(output)["summary_json"].item()))
    if abs(float(summary["r10"]) - float(final["test_recall@10"])) > 1e-12:
        return fail(generation, "merged trace recall disagrees with test_final")
    receipt = {
        "schema": "genrec.issue415.merge/1",
        "status": "completed",
        "arm": args.arm,
        "generation": str(generation.relative_to(REPO)) if generation.is_relative_to(REPO) else str(generation),
        "run_id": final.get("stage3_run_id"),
        "sid_sha256": final.get("sid_sha256"),
        "checkpoint_sha256": checkpoint_sha,
        "config": final.get("stage3_input_config"),
        "inputs": {path.name: sha(path) for path in sorted(shard_dir.glob("rank*.npz"))},
        "predictions": {path.name: sha(path) for path in sorted((generation / "predictions").glob("rank*.jsonl"))},
        "output": str(output), "output_sha256": sha(output),
        "rows": summary["rows"], "r10": summary["r10"],
        "rank_mismatches": summary["rank_mismatches"],
    }
    (generation / "merge_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
