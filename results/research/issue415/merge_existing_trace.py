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
sys.path.insert(0, str(REPO / "stage3_T5Train"))
from decode_trace import load_archived_predictions, sha, write_trace_from_shards  # noqa: E402
from sid_namespace import raw_to_token, receipt as namespace_receipt  # noqa: E402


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
    manifest_path = generation / "decode_trace_manifest.json"
    if not manifest_path.is_file():
        return fail(generation, "missing decode_trace_manifest.json")
    manifest = json.loads(manifest_path.read_text())
    world = int(manifest.get("world_size", 0))
    # The launcher runs the frozen four-rank protocol on a four-card host and the
    # trainer's single-card branch elsewhere: rank0 alone, batch 4096 per process.
    if world not in (1, 4):
        return fail(generation, "manifest world_size is neither 1 nor 4: " + repr(world))
    expected_ranks = [f"rank{r}.npz" for r in range(world)]
    if names != expected_ranks:
        return fail(generation, "decode-trace shards are not exactly " + "..".join(
            [expected_ranks[0], expected_ranks[-1]]) + ": " + repr(names))
    # The trainer's single-card branch keeps the config's per-process batch
    # (1024) and reports global 1024, exactly as train_start/test_final record.
    batch_per_rank = 1024
    shard_hashes = {path.name: sha(path) for path in shards}
    if manifest.get("shards") != shard_hashes:
        return fail(generation, "manifest shard hashes disagree with files")
    run_id = manifest.get("run_id")
    if not run_id or run_id != final.get("stage3_run_id"):
        return fail(generation, "manifest run_id is empty or disagrees with test_final")
    if Path(manifest.get("generation", "")).resolve() != generation.resolve():
        return fail(generation, "manifest generation path disagrees")
    identity_paths = sorted(shard_dir.glob("rank*.identity.json"))
    identity_names = [path.name for path in identity_paths]
    if identity_names != [f"rank{i}.identity.json" for i in range(world)]:
        return fail(generation, "missing or extra rank identity receipts")
    for rank, path in enumerate(identity_paths):
        ident = json.loads(path.read_text())
        expected_shard = sha(shard_dir / f"rank{rank}.npz")
        if (ident.get("schema") != "genrec.decode_trace.identity/1"
                or ident.get("rank") != rank or ident.get("run_id") != run_id
                or Path(ident.get("generation", "")).resolve() != generation.resolve()
                or ident.get("checkpoint_sha256") != manifest.get("checkpoint_sha256")
                or ident.get("sid_sha256") != manifest.get("sid_sha256")
                or ident.get("world_size") != world
                or ident.get("batch_size_per_rank") != batch_per_rank
                or ident.get("gradient_accumulation") != 1
                or ident.get("global_batch_size") != batch_per_rank * world
                or ident.get("epochs") != 150 or ident.get("seed") != 42
                or ident.get("beam_size") != 20
                or ident.get("shard_sha256") != expected_shard):
            return fail(generation, f"rank{rank} identity receipt disagrees")
    if manifest.get("sid_sha256") != final.get("sid_sha256"):
        return fail(generation, "manifest SID disagrees with test_final")
    if (manifest.get("world_size") != world or manifest.get("batch_size_per_rank") != batch_per_rank
            or manifest.get("gradient_accumulation") != 1
            or manifest.get("global_batch_size") != batch_per_rank * world or manifest.get("epochs") != 150
            or manifest.get("seed") != 42 or manifest.get("beam_size") != 20):
        return fail(generation, "manifest frozen-protocol fields disagree")
    config = final.get("stage3_input_config", {})
    if (config.get("batch_size") != 1024 or config.get("num_epochs") != 150
            or config.get("seed") != 42 or config.get("beam_size") != 20
            or final.get("stage3_world_size") != world
            or final.get("stage3_completed_epochs") != 150):
        return fail(generation, "test_final frozen-protocol fields disagree")
    log_path = generation / "HG_Rec.log"
    if not log_path.is_file() or "Epoch 150/150" not in log_path.read_text(errors="replace"):
        return fail(generation, "actual training log does not show completion")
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
    pred_rows = sorted(int(row["global_row"]) for row in predictions)
    if pred_rows != list(range(int(final["n_eval"]))):
        return fail(generation, "predictions do not cover the complete unique test rows")
    if pred_rows != sorted(global_rows):
        return fail(generation, "prediction rows and trace shards differ")
    sid = REPO / final["sid_path"] if not Path(final["sid_path"]).is_absolute() else Path(final["sid_path"])
    if not sid.is_file() or sha(sid) != final["sid_sha256"]:
        return fail(generation, "SID sha256 does not match test_final")
    sid_payload = json.loads(sid.read_text())
    for row in predictions:
        item = int(row["target_item"])
        expected = sid_payload.get(str(item))
        # Predictions are written in the model token namespace: every raw SID
        # component is shifted by +1 (dataset.item2code).  The archive SID
        # mapping is zero-based, so compare against ``raw + 1``.
        expected_tokens = (None if expected is None else raw_to_token(expected[:4]))
        if expected_tokens is None or tuple(int(v) for v in row["target_sid"]) != expected_tokens:
            return fail(generation, "prediction target_sid is not the token(raw+1) image of SID mapping")
        rank = -1 if row["target_rank"] is None else int(row["target_rank"])
        if bool(row.get("hit", rank >= 0 and rank < 10)) != (rank >= 0 and rank < 10):
            return fail(generation, "prediction hit disagrees with target_rank")
    checkpoint = Path(final["best_checkpoint"])
    if not checkpoint.is_file():
        return fail(generation, "missing checkpoint")
    checkpoint_sha = sha(checkpoint)
    if manifest.get("checkpoint_sha256") != checkpoint_sha:
        return fail(generation, "manifest checkpoint disagrees with file")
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
        "sid_namespace": namespace_receipt(),
    }
    (generation / "merge_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 - every parse/IO failure gets a receipt
        import sys as _sys
        args = _sys.argv
        target = None
        for i, value in enumerate(args):
            if value == "--generation" and i + 1 < len(args):
                target = Path(args[i + 1])
        if target is not None:
            generation = target if target.is_absolute() else (REPO / target).resolve()
            if generation.is_dir():
                fail(generation, type(exc).__name__ + ": " + str(exc))
        raise
