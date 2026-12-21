from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import dataset as D  # noqa: E402


def _write_sid(path: Path, rows: list[list[int]]) -> None:
    payload = {str(i): row for i, row in enumerate(rows)}
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_fixed_token_layout_is_shared_by_smaller_sid(tmp_path, monkeypatch) -> None:
    sid_path = tmp_path / "item_sids.json"
    # RQ2 continuous arms reach raw fourth-level collision codes up to 789
    # (G1_uniform); the unified layout must include them without colliding
    # with user/EOS.
    _write_sid(sid_path, [[1, 0, 0, 768], [255, 255, 255, 789]])
    monkeypatch.setattr(D.GenRecDataset, "_prepare_data", lambda self: [])
    dataset = D.GenRecDataset(
        str(tmp_path / "train.parquet"),
        str(sid_path),
        "train",
        [256, 256, 256, 1],
        20,
    )
    assert dataset.semantic_vocab_size == D.FIXED_SEMANTIC_VOCAB_SIZE
    assert dataset.base_user_token == D.FIXED_BASE_USER_TOKEN
    assert dataset.user_token_for(0) == D.FIXED_BASE_USER_TOKEN
    assert dataset.eos_token == D.FIXED_EOS_TOKEN
    assert dataset.vocab_size == D.FIXED_VOCAB_SIZE
    assert dataset.max_sid_token <= dataset.semantic_vocab_size
    assert dataset.max_sid_token == 790
    assert dataset.base_user_token > dataset.semantic_vocab_size
    assert dataset.eos_token > dataset.semantic_vocab_size


def test_fixed_token_layout_rejects_sid_above_semantic_bound(tmp_path, monkeypatch) -> None:
    sid_path = tmp_path / "item_sids.json"
    too_high = int(D.FIXED_SEMANTIC_VOCAB_SIZE)
    _write_sid(sid_path, [[too_high, 0, 0, 768]])
    monkeypatch.setattr(D.GenRecDataset, "_prepare_data", lambda self: [])
    with pytest.raises(ValueError):
        D.GenRecDataset(
            str(tmp_path / "train.parquet"),
            str(sid_path),
            "train",
            [256, 256, 256, 1],
            20,
        )
