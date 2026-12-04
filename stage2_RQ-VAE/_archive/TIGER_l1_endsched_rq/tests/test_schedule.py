"""Issue #288 R03: the deterministic known-answer tests for the frozen pair-weight schedule."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from train_rqvae import PAIR_END_FRACTION, PAIR_END_MULTIPLIER, PAIR_RAMP_STEPS, _pair_scale


def test_the_schedule_at_the_known_fraction_points():
    total = 18000
    assert _pair_scale(0, total) == 0.0
    assert _pair_scale(PAIR_RAMP_STEPS // 2, total) == pytest.approx(0.5)
    assert _pair_scale(PAIR_RAMP_STEPS, total) == pytest.approx(1.0)
    assert _pair_scale(int(0.5 * total), total) == pytest.approx(1.0)
    assert _pair_scale(int(PAIR_END_FRACTION * total), total) == pytest.approx(1.0)
    assert _pair_scale(int(0.9 * total), total) == pytest.approx(3.0)
    assert _pair_scale(total, total) == pytest.approx(PAIR_END_MULTIPLIER)


def test_the_schedule_is_monotone_and_bounded():
    total = 18000
    values = [_pair_scale(step, total) for step in range(0, total + 1, 500)]
    assert all(b >= a for a, b in zip(values, values[1:]))
    assert max(values) == PAIR_END_MULTIPLIER
    assert min(values) == 0.0


def test_the_schedule_without_a_total_stays_in_the_warmup():
    assert _pair_scale(0, 0) == 0.0
    assert _pair_scale(PAIR_RAMP_STEPS, 0) == pytest.approx(1.0)
