"""Rank identity receipt for same-run decode traces (Issue #421)."""
from pathlib import Path


def trace_identity(config, rank, world_size, cur_time, checkpoint_sha256, sid_sha256,
                   shard_sha256, accumulation=1):
    """Build from rank-shared config; never use rank0-only log_path."""
    generation = Path(config["log_path"]) / config["dataset_name"] / cur_time
    local = int(config["batch_size"])
    return {
        "schema": "genrec.decode_trace.identity/1",
        "rank": int(rank),
        "run_id": str(generation.resolve()),
        "generation": str(generation),
        "checkpoint_sha256": checkpoint_sha256,
        "sid_sha256": sid_sha256,
        "world_size": int(world_size),
        "batch_size_per_rank": local,
        "gradient_accumulation": int(accumulation),
        "global_batch_size": local * int(world_size) * int(accumulation),
        "epochs": int(config["num_epochs"]),
        "seed": int(config["seed"]),
        "beam_size": int(config["beam_size"]),
        "shard_sha256": shard_sha256,
    }
