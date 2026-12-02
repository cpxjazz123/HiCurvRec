"""Issue #446: the ER and the participation ratio are distinct quantities."""
from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[4] / "results/research/issue354/stage2_metrics_354_r3b.py"


def _module():
    spec = importlib.util.spec_from_file_location("r3b_metrics", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_hard_er_is_a_ratio_not_the_participation():
    module = _module()
    assert module.hard_er(0.4, 0.2) == (2.0, None)
    assert module.hard_er(0.4, 0.8) == (0.5, None)


def test_zero_numerator_is_a_legal_zero_ratio():
    module = _module()
    assert module.hard_er(0.0, 0.5) == (0.0, None)


def test_zero_denominator_and_non_finite_are_not_computable():
    module = _module()
    er, note = module.hard_er(0.5, 0.0)
    assert er is None and "not computable" in note
    import math
    er, note = module.hard_er(0.5, math.nan)
    assert er is None and "not computable" in note
    er, note = module.hard_er(0.5, 1.5)
    assert er is None and "not computable" in note


def test_participation_differs_from_er_for_a_non_uniform_sid():
    import numpy as np
    from collections import Counter
    # non-uniform L1 distribution: participation ~2.4, clearly not a hit ratio
    labels = np.array([0, 0, 0, 1, 1, 2] * 10)
    c = Counter(labels.tolist())
    participation = float(sum(c.values()) ** 2 / sum(v ** 2 for v in c.values()))
    assert participation != 2.0 / 3.0
    module = _module()
    er, _ = module.hard_er(0.5, 0.5)
    assert er == 1.0 != participation
