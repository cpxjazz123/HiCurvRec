"""Regression: the decode-trace producer must merge all prediction shards (DDP runs).

The fault (issue #340 follow-up): the producer read only predictions/rank0.jsonl; the 4-rank DDP
Stage3 writes rank0..rank3.jsonl, so the archived array (6,193 rows) broadcast-failed against the
replay (24,772 rows). The loader now merges every shard and sorts by the global row.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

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


def test_merge_carries_competition_fields_from_all_ranks():
    """Issue #469: every shard field survives the 4-rank merge and CSV export."""
    with tempfile.TemporaryDirectory(dir=str(HERE)) as tmp:
        generation = Path(tmp)
        shard_dir = generation / "decode_trace_shards"
        shard_dir.mkdir()
        (generation / "predictions").mkdir()
        sid = generation / "item_sids.json"
        sid.write_text(json.dumps({
            str(100 + i): [10 + i, 20 + i, 30 + i, 9] for i in range(4)
        }))
        checkpoint = generation / "rqvae_best.pth"
        checkpoint.write_bytes(b"checkpoint")
        (generation / "test_final.json").write_text(json.dumps({
            "best_checkpoint": str(checkpoint),
            "sid_path": str(sid),
            "sid_sha256": module.sha(sid),
            "stage3_input_config": {"infer_size": 2},
        }))
        for i in range(4):
            target_tokens = np.asarray([[i + 1, i + 2, i + 3, 9]], dtype=np.int64)
            arrays = {
                "global_row": np.asarray([i], dtype=np.int64),
                "target_item": np.asarray([100 + i], dtype=np.int64),
                "target_sid": target_tokens,
                "hit": np.asarray([0], dtype=np.int64),
                "item_rank": np.asarray([-1], dtype=np.int64),
                "sid_in_final": np.asarray([0], dtype=np.int64),
                "sid_final_rank": np.asarray([-1], dtype=np.int64),
                "forced_hit": np.asarray([-1], dtype=np.int64),
            }
            for step in (1, 2, 3):
                arrays[f"L{step}_rank"] = np.asarray([step], dtype=np.int64)
                arrays[f"L{step}_beam"] = np.asarray([i], dtype=np.int64)
                arrays[f"L{step}_survived"] = np.asarray([1], dtype=np.int64)
                arrays[f"L{step}_parent_score"] = np.asarray([100 * step + i], dtype=np.int64)
                arrays[f"L{step}_token_lp"] = np.asarray([-10 * step - i], dtype=np.int64)
                arrays[f"L{step}_cut"] = np.asarray([1000 + 10 * step + i], dtype=np.int64)
                arrays[f"L{step}_sib"] = np.asarray([2 + i], dtype=np.int64)
                arrays[f"L{step}_gap"] = np.asarray([500 + 10 * step + i], dtype=np.int64)
            np.savez(shard_dir / f"rank{i}.npz", **arrays)
            with (generation / "predictions" / f"rank{i}.jsonl").open("w") as handle:
                handle.write(json.dumps({
                    "global_row": i,
                    "target_rank": -1,
                    "target_item": 100 + i,
                    "target_sid": target_tokens[0].tolist(),
                    "hit": False,
                }) + "\n")
        output = module.write_trace_from_shards(
            generation, arm="TEST", checkpoint=checkpoint,
            config={"infer_size": 2}, trace_dir=shard_dir)
        with np.load(output) as data:
            for key in ("L1_parent_score", "L1_token_lp", "L1_cut", "L1_sib", "L1_gap"):
                assert key in data.files
            assert data["L3_parent_score"].tolist() == [300, 301, 302, 303]
            assert data["L2_gap"].tolist() == [520, 521, 522, 523]
        table = output.with_name(module.DERIVED_TABLE)
        rows, meta = module.read_derived_table(table)
        assert len(rows) == 4
        assert "L1_parent_score" not in rows[1]  # not exported as a data column
        assert (rows[1]["L1_gap"], rows[1]["L1_sib"], rows[1]["L2_beam"]) == (511, 3, 1)
        assert (rows[1]["target_L1_code"], rows[1]["target_L2_code"],
                rows[1]["target_L3_code"]) == (11, 21, 31)
        assert meta["has_competition_fields"] is True
        assert meta["rows"] == 4 and len(rows[0]) == len(meta["columns"])
