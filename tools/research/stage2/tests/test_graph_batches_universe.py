"""Banks from another dataset must not build an order over this tree's universe."""
from __future__ import annotations

import numpy as np

from tools.research.stage2 import graph_batches


def test_out_of_universe_banks_are_skipped(tmp_path, monkeypatch):
    banks = {"g3": np.array([[0, 5, 12], [12, 40, 9982]], dtype=np.int64)}
    monkeypatch.setattr(graph_batches, "load_banks", lambda: banks)
    assert graph_batches.install(tmp_path, universe=9922) is None
    assert not (tmp_path / graph_batches.ORDER_FILENAME).exists()


def test_in_universe_banks_still_build_the_order(tmp_path, monkeypatch):
    banks = {"g3": np.array([[0, 5, 12], [3, 7, 9]], dtype=np.int64)}
    monkeypatch.setattr(graph_batches, "load_banks", lambda: banks)
    target = graph_batches.install(tmp_path, universe=16)
    assert target is not None and target.exists()
    order = np.load(target)
    assert sorted(order.tolist()) == list(range(16))
