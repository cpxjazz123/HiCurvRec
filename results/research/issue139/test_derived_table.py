"""The compact decode-trace table must mirror the archived arrays and identity."""
from __future__ import annotations

import csv
import importlib.util
import json
import math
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


def _competition_arrays() -> dict:
    arrays = _arrays()
    arrays.update({
        "target_item": np.array([2, 3, 4], dtype=np.int64),
        "L1_gap": np.array([5, -20, 0], dtype=np.int64),
        "L2_gap": np.array([500, -2000, 0], dtype=np.int64),
        "L3_gap": np.array([-1000, 0, 25], dtype=np.int64),
        "L1_sib": np.array([3, 1, 1], dtype=np.int64),
        "L2_sib": np.array([1, 0, 2], dtype=np.int64),
        "L3_sib": np.array([0, 1, 1], dtype=np.int64),
    })
    for step in (1, 2, 3):
        arrays[f"L{step}_beam"] = np.array([0, 1, -1], dtype=np.int64)
    return arrays


def test_extended_table_writes_gap_sib_codes_beam_and_meta(tmp_path):
    arrays = _competition_arrays()
    output = tmp_path / "decode_trace.npz"
    np.savez_compressed(output, **arrays)
    identity = {"checkpoint_sha256": "a" * 64, "sid_sha256": "b" * 64}
    item_sids = {"2": [5, 6, 7, 9], "3": [8, 9, 10, 9], "4": [11, 12, 13, 9]}
    table = module.write_derived_table(output, arrays, identity, item_sids)
    rows = list(csv.DictReader(table.open()))
    assert len(rows) == 3
    assert list(rows[0]) == list(module.DERIVED_COLUMNS) + list(module.COMPETITION_COLUMNS) + [
        "checkpoint_sha256", "sid_sha256"]
    assert (rows[0]["L1_gap"], rows[0]["L1_sib"]) == ("5", "3")
    assert (rows[1]["L2_gap"], rows[1]["L2_sib"]) == ("-2000", "0")
    assert (rows[0]["target_L1_code"], rows[0]["target_L2_code"],
            rows[0]["target_L3_code"]) == ("5", "6", "7")
    assert (rows[0]["L1_beam"], rows[1]["L2_beam"], rows[2]["L3_beam"]) == ("0", "1", "-1")
    meta = json.loads((tmp_path / "decode_trace_table.meta.json").read_text())
    assert meta["columns"] == list(rows[0])
    assert meta["rows"] == 3
    assert meta["has_competition_fields"] is True
    parsed, loaded = module.read_derived_table(table)
    assert len(parsed) == 3 and loaded["rows"] == 3


def test_legacy_table_reader_marks_competition_columns_unknown(tmp_path):
    path = tmp_path / "decode_trace_table.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow((*module.DERIVED_COLUMNS, "checkpoint_sha256", "sid_sha256"))
        writer.writerow((0, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, "a", "b"))
    rows, meta = module.read_derived_table(path)
    assert meta == {}
    assert rows[0]["L1_gap"] is None and rows[0]["L1_sib"] is None
    assert rows[0]["target_L1_code"] is None
    with path.with_name("decode_trace_table.meta.json").open("w") as handle:
        json.dump({"columns": ["wrong"], "rows": 1}, handle)
    try:
        module.read_derived_table(path)
    except ValueError:
        pass
    else:
        raise AssertionError("meta/header mismatch was accepted")


def test_handcrafted_beam_gap_sign_and_sibling_count():
    import torch

    slot_fill = torch.ones((1, 4), dtype=torch.bool)

    # Case 1: three retained entries share the correct parent (sibling crowding).
    # normalised gap = 1.5 - 2/2 - 0/2 = +0.5; the wrong raw-scale gap is -0.5.
    sibling_slots = torch.tensor([[0, 0, 1, 0]])
    sibling_best = torch.tensor([0])
    sibling_gap = module.normalized_gap(
        torch.tensor([2.0]), torch.tensor([0.0]), torch.tensor([1.5]), 2)
    assert module.sibling_count(sibling_slots, slot_fill, sibling_best).item() == 3
    assert sibling_gap.item() == 0.5
    assert (torch.tensor([1.5]) - torch.tensor([2.0])).item() == -0.5

    # Case 2: only the correct parent is retained; another parent's higher
    # cumulative score sets the cut, so the target is excluded across parents.
    cross_slots = torch.tensor([[0, 1, 2, 3]])
    cross_best = torch.tensor([2])
    cross_gap = module.normalized_gap(
        torch.tensor([2.0]), torch.tensor([0.0]), torch.tensor([3.0]), 2)
    assert module.sibling_count(cross_slots, slot_fill, cross_best).item() == 1
    assert cross_gap.item() == 2.0

    # Case 3: local rank >= 20 (sort failure); sib/gap must still be defined.
    rank = 20
    failed_gap = module.normalized_gap(
        torch.tensor([0.0]), torch.tensor([-9.0]), torch.tensor([1.0]), 1)
    assert rank >= 20
    assert module.sibling_count(sibling_slots, slot_fill, sibling_best).item() == 3
    assert math.isfinite(failed_gap.item()) and failed_gap.item() > 0
    assert module.sibling_count(torch.tensor([[0, 0, 1, 1]]), slot_fill,
                                torch.tensor([0])).item() == 2


def _reference_rows(arrays, item_sids, checkpoint_sha, sid_sha):
    """The pre-vectorisation row logic, kept as the exactness oracle."""
    rows = []
    for index in range(len(arrays["global_row"])):
        values = [int(arrays[column][index]) for column in module.DERIVED_COLUMNS]
        target = module._target_codes(int(arrays["target_item"][index]), item_sids)
        head = [int(arrays[f"L{step}_gap"][index]) for step in (1, 2, 3)]
        head += [int(arrays[f"L{step}_sib"][index]) for step in (1, 2, 3)]
        head += list(target)
        head += [int(arrays[f"L{step}_beam"][index]) for step in (1, 2, 3)]
        rows.append(values + head + [checkpoint_sha, sid_sha])
    return rows


def test_vectorised_table_matches_the_row_reference_exactly(tmp_path):
    rng = np.random.default_rng(7)
    n = 257
    arrays = {column: rng.integers(-1000, 1000, size=n, dtype=np.int64)
              for column in module.DERIVED_COLUMNS}
    arrays["global_row"] = np.arange(n, dtype=np.int64)
    arrays["identity_json"] = np.array(json.dumps({
        "checkpoint_sha256": "a" * 64, "sid_sha256": "b" * 64}))
    arrays["target_item"] = rng.integers(-2, 40, size=n, dtype=np.int64)
    for step in (1, 2, 3):
        arrays[f"L{step}_gap"] = rng.integers(-5000, 5000, size=n, dtype=np.int64)
        arrays[f"L{step}_sib"] = rng.integers(0, 20, size=n, dtype=np.int64)
        arrays[f"L{step}_beam"] = rng.integers(-1, 20, size=n, dtype=np.int64)
    item_sids = {str(item): [item, item + 1, item + 2, 9] for item in range(30)}
    item_sids["31"] = [1, 2]  # too short: must fall back to -1/-1/-1
    output = tmp_path / "decode_trace.npz"
    np.savez_compressed(output, **arrays)
    identity = {"checkpoint_sha256": "a" * 64, "sid_sha256": "b" * 64}
    table = module.write_derived_table(output, arrays, identity, item_sids)
    with table.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    expected_header = (list(module.DERIVED_COLUMNS) + list(module.COMPETITION_COLUMNS)
                       + ["checkpoint_sha256", "sid_sha256"])
    assert rows[0] == expected_header
    expected = _reference_rows(arrays, item_sids, "a" * 64, "b" * 64)
    assert rows[1:] == [[str(value) for value in row] for row in expected]
    assert len(rows) - 1 == n
