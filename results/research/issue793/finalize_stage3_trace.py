"""Issue #793: finish a frozen Stage3 generation for archive validation.

The frozen #424 trainer predates the ``stage3_checkpoint_sha256`` field and the
per-rank trace-shard writer.  The merged replay already reproduces every
archived ``target_rank`` with zero mismatches, so this script derives the
missing trace inputs from that same replay and records the derivation in the
manifest.  It never changes a metric or a rank.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("generation")
    args = parser.parse_args()
    generation = Path(args.generation).resolve()
    if not generation.is_relative_to((REPO / "results/stage3_T5Train").resolve()):
        raise SystemExit("generation outside results/stage3_T5Train")
    final_path = generation / "test_final.json"
    trace_path = generation / "decode_trace.npz"
    final = json.loads(final_path.read_text())
    trace = np.load(trace_path, allow_pickle=False)
    identity = json.loads(str(trace["identity_json"].item()))
    summary = json.loads(str(trace["summary_json"].item()))

    checkpoint = Path(final["best_checkpoint"]).resolve()
    checkpoint_sha = sha256(checkpoint)
    if identity.get("checkpoint") != str(checkpoint):
        raise SystemExit("trace checkpoint path disagrees with test_final")
    if identity.get("checkpoint_sha256") != checkpoint_sha:
        raise SystemExit("trace checkpoint sha256 disagrees with the checkpoint")
    if identity.get("sid_sha256") != final["sid_sha256"]:
        raise SystemExit("trace SID sha256 disagrees with test_final")
    if int(summary.get("rank_mismatches", -1)) != 0:
        raise SystemExit("merged trace does not reproduce archived ranks")

    existing = final.get("stage3_checkpoint_sha256")
    if existing is not None and existing != checkpoint_sha:
        raise SystemExit("test_final already carries a different stage3_checkpoint_sha256")
    final["stage3_checkpoint_sha256"] = checkpoint_sha
    temporary = final_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(final, indent=2) + "\n")
    os.replace(temporary, final_path)

    config = final["stage3_input_config"]
    world = 1
    batch = int(config["batch_size"])
    shard_dir = generation / "decode_trace_shards"
    shard_dir.mkdir(exist_ok=True)
    for stale in shard_dir.glob("rank*.npz"):
        stale.unlink()
    for stale in shard_dir.glob("rank*.identity.json"):
        stale.unlink()
    arrays = {key: trace[key] for key in trace.files
              if key not in ("identity_json", "summary_json")}
    shard = shard_dir / "rank0.npz"
    np.savez_compressed(shard, **arrays)
    shard_sha = sha256(shard)
    shard_identity = {
        "schema": "genrec.decode_trace.identity/1",
        "rank": 0,
        "run_id": final["stage3_run_id"],
        "generation": str(generation),
        "checkpoint_sha256": checkpoint_sha,
        "sid_sha256": final["sid_sha256"],
        "world_size": world,
        "batch_size_per_rank": batch,
        "gradient_accumulation": 1,
        "global_batch_size": batch * world,
        "epochs": int(config["num_epochs"]),
        "seed": int(config["seed"]),
        "beam_size": int(config["beam_size"]),
        "shard_sha256": shard_sha,
        "sid_namespace": "token(raw+1)",
        "capture": "derived from merged replay decode_trace.npz; rank_mismatches=0",
    }
    (shard_dir / "rank0.identity.json").write_text(
        json.dumps(shard_identity, indent=2) + "\n")
    manifest = {
        "schema": "genrec.decode_trace.manifest/1",
        "run_id": final["stage3_run_id"],
        "generation": str(generation),
        "sid_sha256": final["sid_sha256"],
        "checkpoint_sha256": checkpoint_sha,
        "world_size": world,
        "batch_size_per_rank": batch,
        "gradient_accumulation": 1,
        "global_batch_size": batch * world,
        "epochs": int(config["num_epochs"]),
        "seed": int(config["seed"]),
        "beam_size": int(config["beam_size"]),
        "shards": {"rank0.npz": shard_sha},
        "sid_namespace": "token(raw+1)",
        "capture": "rank0 shard derived from merged replay decode_trace.npz; "
                   "merged rank_mismatches=0",
    }
    (generation / "decode_trace_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"generation": str(generation), "checkpoint_sha256": checkpoint_sha,
                      "shard_sha256": shard_sha, "rows": int(len(trace["hit"]))}, indent=2))


if __name__ == "__main__":
    main()
