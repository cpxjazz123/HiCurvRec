"""Materialize the Stage4 receipts for one single-GPU Stage3 generation.

The single-GPU Stage3 path writes the merged decode trace through
``results/research/issue139/decode_trace.py`` but does not emit the rank shard,
manifest, or the checkpoint hash that Stage4 audits.  This script derives those
from the already archived artifacts; it does not re-decode or retrain.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        raise SystemExit("usage: materialize_stage4.py <generation>")
    generation = Path(argv[1]).resolve()
    final_path = generation / "test_final.json"
    final = json.loads(final_path.read_text())
    checkpoint = Path(final["best_checkpoint"]).resolve()
    checkpoint_sha = sha256(checkpoint)
    trace_path = generation / "decode_trace.npz"
    with np.load(trace_path, allow_pickle=False) as data:
        arrays = {key: np.asarray(data[key]) for key in data.files}

    predictions = []
    for path in sorted((generation / "predictions").glob("rank*.jsonl")):
        predictions.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    predictions.sort(key=lambda row: int(row["global_row"]))
    target_sid = np.asarray([row["target_sid"][:4] for row in predictions], dtype=np.int64)
    if arrays["target_sid"].shape != target_sid.shape or not np.array_equal(
            arrays["target_sid"].astype(np.int64), target_sid):
        raise SystemExit("trace target_sid disagrees with archived predictions")
    rank = np.asarray([-1 if row["target_rank"] is None else int(row["target_rank"])
                       for row in predictions], dtype=np.int64)
    if not np.array_equal(arrays["item_rank"].astype(np.int64), rank):
        raise SystemExit("trace item_rank disagrees with archived predictions")

    # A single-GPU run has exactly one rank shard covering all test rows.
    shard_dir = generation / "decode_trace_shards"
    shard_dir.mkdir(exist_ok=True)
    shard = {key: value for key, value in arrays.items()
             if key not in ("identity_json", "summary_json")}
    shard_path = shard_dir / "rank0.npz"
    np.savez_compressed(shard_path, **shard)
    shard_sha = sha256(shard_path)
    world = int(final["stage3_world_size"])
    batch = int(final["stage3_input_config"]["batch_size"])
    identity = {
        "schema": "genrec.decode_trace.identity/1", "rank": 0,
        "run_id": str(generation), "generation": str(generation),
        "checkpoint_sha256": checkpoint_sha, "sid_sha256": final["sid_sha256"],
        "world_size": world, "batch_size_per_rank": batch,
        "gradient_accumulation": 1, "global_batch_size": batch * world,
        "epochs": int(final["stage3_completed_epochs"]),
        "seed": int(final["stage3_input_config"]["seed"]),
        "beam_size": int(final["stage3_input_config"]["beam_size"]),
        "shard_sha256": shard_sha, "sid_namespace": "token(raw+1)",
    }
    (shard_dir / "rank0.identity.json").write_text(json.dumps(identity, indent=2), encoding="utf-8")
    manifest = {
        "schema": "genrec.decode_trace.manifest/1", "run_id": str(generation),
        "generation": str(generation), "sid_sha256": final["sid_sha256"],
        "checkpoint_sha256": checkpoint_sha, "world_size": world,
        "batch_size_per_rank": batch, "gradient_accumulation": 1,
        "global_batch_size": batch * world,
        "epochs": int(final["stage3_completed_epochs"]),
        "seed": int(final["stage3_input_config"]["seed"]),
        "beam_size": int(final["stage3_input_config"]["beam_size"]),
        "shards": {"rank0.npz": shard_sha}, "sid_namespace": "token(raw+1)",
    }
    (generation / "decode_trace_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")

    if final.get("stage3_checkpoint_sha256") not in (None, checkpoint_sha):
        raise SystemExit("test_final checkpoint hash disagrees with the checkpoint")
    final["stage3_checkpoint_sha256"] = checkpoint_sha
    final_path.write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(json.dumps({"generation": str(generation), "checkpoint_sha256": checkpoint_sha,
                      "shard_sha256": shard_sha, "rows": len(target_sid),
                      "mode": "single-gpu"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
