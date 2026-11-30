"""Regression: the decode-trace producer must merge all prediction shards (DDP runs).

The fault (issue #340 follow-up): the producer read only predictions/rank0.jsonl; the 4-rank DDP
Stage3 writes rank0..rank3.jsonl, so the archived array (6,193 rows) broadcast-failed against the
replay (24,772 rows). The loader now merges every shard and sorts by the global row.
"""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import importlib.util

spec = importlib.util.spec_from_file_location("decode_trace", HERE / "decode_trace.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_merges_the_four_ddp_shards_in_global_row_order():
    with tempfile.TemporaryDirectory(dir=str(HERE)) as tmp:
        generation = Path(tmp)
        (generation / "predictions").mkdir()
        rows = {i: {"global_row": i, "target_rank": i % 7, "target_item": 100 + i} for i in range(40)}
        # the DDP shards hold interleaved row sets, each file out of order
        for rank in range(4):
            shard = [rows[i] for i in range(rank, 40, 4)]
            shard.reverse()
            with (generation / "predictions" / f"rank{rank}.jsonl").open("w") as handle:
                for row in shard:
                    handle.write(json.dumps(row) + "\n")
        merged = module.load_archived_predictions(generation)
        assert [int(row["global_row"]) for row in merged] == list(range(40))
        assert [int(row["target_rank"]) for row in merged] == [i % 7 for i in range(40)]


def test_single_shard_still_works():
    with tempfile.TemporaryDirectory(dir=str(HERE)) as tmp:
        generation = Path(tmp)
        (generation / "predictions").mkdir()
        rows = [{"global_row": i, "target_rank": -1, "target_item": 5} for i in range(3)]
        with (generation / "predictions" / "rank0.jsonl").open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
        merged = module.load_archived_predictions(generation)
        assert [int(row["global_row"]) for row in merged] == [0, 1, 2]


def test_missing_predictions_refuse():
    with tempfile.TemporaryDirectory(dir=str(HERE)) as tmp:
        generation = Path(tmp)
        (generation / "predictions").mkdir()
        try:
            module.load_archived_predictions(generation)
        except SystemExit:
            return
        raise AssertionError("a generation without prediction shards must be refused")
