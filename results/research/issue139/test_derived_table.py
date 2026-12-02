"""The compact decode-trace table must mirror the archived arrays and identity."""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("decode_trace_table", HERE / "decode_trace.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def _arrays() -> dict:
    return {
        "global_row": np.arange(3, dtype=np.int64),
        "hit": np.array([1, 0, 1], dtype=np.int64),
        "item_rank": np.array([0, -1, 2], dtype=np.int64),
        "L1_rank": np.array([0, 1, 0], dtype=np.int64),
        "L2_rank": np.array([0, 1, 2], dtype=np.int64),
        "L3_rank": np.array([1, 2, 0], dtype=np.int64),
        "L1_survived": np.array([1, 1, 1], dtype=np.int64),
        "L2_survived": np.array([1, 0, 1], dtype=np.int64),
        "L3_survived": np.array([1, 0, 1], dtype=np.int64),
        "sid_in_final": np.array([1, 0, 1], dtype=np.int64),
        "sid_final_rank": np.array([0, -1, 1], dtype=np.int64),
        "identity_json": np.array(json.dumps({
            "checkpoint_sha256": "a" * 64, "sid_sha256": "b" * 64,
        })),
    }


def test_table_has_required_columns_and_identity_hashes(tmp_path):
    output = tmp_path / "decode_trace.npz"
    np.savez_compressed(output, **_arrays())
    table = module.write_derived_table(
        output, _arrays(), {"checkpoint_sha256": "a" * 64, "sid_sha256": "b" * 64})
    rows = list(csv.DictReader(table.open()))
    assert list(rows[0]) == [
        "global_row", "hit", "item_rank", "L1_rank", "L2_rank", "L3_rank",
        "L1_survived", "L2_survived", "L3_survived", "sid_in_final",
        "sid_final_rank", "checkpoint_sha256", "sid_sha256",
    ]
    assert len(rows) == 3
    assert rows[1]["global_row"] == "1"
    assert rows[1]["hit"] == "0"
    assert rows[1]["item_rank"] == "-1"
    assert rows[0]["checkpoint_sha256"] == "a" * 64
    assert rows[2]["sid_sha256"] == "b" * 64


def test_ensure_table_rebuilds_from_npz(tmp_path):
    output = tmp_path / "decode_trace.npz"
    np.savez_compressed(output, **_arrays())
    table = module.ensure_derived_table(output)
    assert table.is_file()
    assert table.name == "decode_trace_table.csv"
    assert len(table.read_text().splitlines()) == 4
