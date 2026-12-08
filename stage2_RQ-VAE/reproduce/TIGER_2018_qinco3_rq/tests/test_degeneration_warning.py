"""Issue #941: the known QINCo collapse must be recorded, not abort the run.

The locked v2 version raised at the first eval when any level had <=2 active
codes.  The issue authorises exactly this known-collapse run, so the guard is
a warning predicate the trainer records and continues past.
"""
from __future__ import annotations

import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import train_rqvae  # noqa: E402


def test_degeneration_predicate_marks_the_known_collapse():
    assert train_rqvae.is_degenerate([2, 3, 11]) is True
    assert train_rqvae.is_degenerate([1, 5, 14]) is True
    assert train_rqvae.is_degenerate([3, 5, 14]) is False
