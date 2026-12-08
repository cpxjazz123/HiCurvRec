"""Issue #682/#920: the SID export keeps the unique three codes and adds the
constant collision-counter namespace column required by Stage 4."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import train_rqvae as entry  # noqa: E402


def test_export_keeps_the_selected_three_codes_and_adds_counter():
    tokens = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64)
    rows = entry._sid_rows(tokens, [10, 10, 10])
    assert rows.shape == (2, 4)
    assert np.array_equal(rows[:, :3], tokens)
    assert np.all(rows[:, 3] == 30)


def test_export_rejects_duplicate_triples_instead_of_padding():
    tokens = np.array([[1, 2, 3], [1, 2, 3]], dtype=np.int64)
    with pytest.raises(RuntimeError, match="duplicate|unique"):
        entry._sid_rows(tokens, [10, 10, 10])


def test_export_rejects_a_code_outside_the_shared_table():
    with pytest.raises(ValueError):
        entry._sid_rows(np.array([[1, 2, 10]], dtype=np.int64), [10, 10, 10])


def test_export_rejects_a_row_of_the_wrong_width():
    with pytest.raises(ValueError):
        entry._sid_rows(np.array([[1, 2, 3, 4]], dtype=np.int64), [10, 10, 10])
