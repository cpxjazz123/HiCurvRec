from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import dataset as D  # noqa: E402


def _write_sid(path: Path, rows: list[list[int]]) -> None:
    path.write_text(
        json.dumps({str(i): row for i, row in enumerate(rows)}),
        encoding="utf-8",
    )


def _dataset(tmp_path, monkeypatch, rows):
    sid_path = tmp_path / "item_sids.json"
    _write_sid(sid_path, rows)
    monkeypatch.setattr(D.GenRecDataset, "_prepare_data", lambda self: [])
    return D.GenRecDataset(
        str(tmp_path / "train.parquet"),
        str(sid_path),
        "train",
        [256, 256, 256, 1],
        20,
    )


def test_dynamic_vocabulary_follows_each_sids_max_raw_token(tmp_path, monkeypatch) -> None:
    cases = [
        ([[1, 0, 0, 768], [255, 255, 255, 787]], 788),
        ([[1, 0, 0, 768], [255, 255, 255, 789]], 790),
        ([[1, 0, 0, 768], [255, 255, 255, 800]], 801),
    ]
    observed = []
    for rows, expected_max_sid_token in cases:
        dataset = _dataset(tmp_path, monkeypatch, rows)
        assert dataset.max_sid_token == expected_max_sid_token
        assert dataset.semantic_vocab_size == expected_max_sid_token
        assert dataset.base_user_token == expected_max_sid_token + 1
        assert dataset.user_token_for(0) == expected_max_sid_token + 1
        assert dataset.eos_token == expected_max_sid_token + 2
        assert dataset.vocab_size == expected_max_sid_token + 3
        observed.append((dataset.semantic_vocab_size, dataset.eos_token, dataset.vocab_size))
    assert len(set(observed)) == len(cases)
    assert observed[0] == (788, 790, 791)
    assert observed[1] == (790, 792, 793)
    assert observed[2] == (801, 803, 804)
