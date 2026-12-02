"""Issue #455: completion must come from the metrics stream, not a log string."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import upload_stage3  # noqa: E402


@pytest.mark.parametrize("records", [
    [],
    [{"event": "train"}],
    [{"event": "train_end"}, {"event": "train"}],
])
def test_nonterminal_metrics_are_rejected(records):
    with pytest.raises(ValueError, match="train_end"):
        upload_stage3.require_terminal_metrics(records)


@pytest.mark.parametrize("terminal", ["train_end", "test"])
def test_terminal_metrics_are_accepted(terminal):
    upload_stage3.require_terminal_metrics([{"event": "train"}, {"event": terminal}])
