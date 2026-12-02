"""Issue #454: the frozen dataset codec and the consumer boundary agree."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "stage3_T5Train"))

from sid_namespace import require_token_for_raw, token_for_raw, token_to_raw  # noqa: E402
pytest.importorskip("torch")
from data.dataset import item2code  # noqa: E402


def test_frozen_codec_zero_max_and_collision_extension(tmp_path):
    raw_rows = [[0, 0, 0, 0], [255, 255, 255, 768], [1, 2, 3, 999]]
    path = tmp_path / "item_sids.json"
    path.write_text(json.dumps({str(i): row for i, row in enumerate(raw_rows)}))
    item_to_code, _, max_token, width = item2code(path)
    assert width == 4
    assert item_to_code[0] == (1, 1, 1, 1)
    assert item_to_code[1] == (256, 256, 256, 769)
    assert item_to_code[2] == (2, 3, 4, 1000)
    assert max_token == 1000


def test_correct_plus_one_is_accepted():
    raw = (0, 255, 768, 999)
    token = (1, 256, 769, 1000)
    assert token_for_raw(raw, token)
    require_token_for_raw(raw, token)
    assert token_to_raw(token) == raw


@pytest.mark.parametrize("token", [
    (0, 255, 768, 999),          # raw misused as token
    (2, 257, 770, 1001),         # double +1
    (1, 256, 768, 1000),         # one position short
    (1, 256, 769, 1001),         # one position drifted
])
def test_wrong_namespace_or_drift_is_rejected(token):
    with pytest.raises(ValueError):
        require_token_for_raw((0, 255, 768, 999), token)
