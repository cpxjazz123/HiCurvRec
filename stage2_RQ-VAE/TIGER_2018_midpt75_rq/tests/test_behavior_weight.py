"""Issue #343: the behavior-contrast weight is fixed at 75% of the original plateau."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))


def _trainer():
    spec = importlib.util.spec_from_file_location("tr343", TREE / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["tr343"] = module
    spec.loader.exec_module(module)
    return module


def test_behavior_weight_is_fixed_at_075_times_the_original():
    tr = _trainer()
    assert tr.BEHAVIOR_WEIGHT_MAX == 0.15
    assert abs(tr.BEHAVIOR_WEIGHT_MAX / 0.20 - 0.75) < 1e-12
    for epoch in (1, 2, 250, 500, 501, 999, 1000):
        assert tr.behavior_weight(epoch) == 0.15


def test_native_constants_unchanged_from_342():
    tr = _trainer()
    assert tr.EPOCHS == 1000
    assert tr.BATCH_SIZE_PER_RANK == 4096
    assert tr.LR == 1e-3
    assert tr.SEED == 42
    assert tr.BEHAVIOR_TEMPERATURE == 0.07
    assert tr.PAIR_BATCH_SIZE_PER_RANK == 2048
