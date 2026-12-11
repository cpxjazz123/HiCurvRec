"""Issue #972: capacity-aware L1 guard, canonical repo definition."""
from __future__ import annotations

K = 256
N = 9922


def guard(collision: float, unique: int, k: int = K, n: int = N) -> str:
    floor = max(0.0, 1.0 - k / n)
    norm = (float(collision) - floor) / (k / n)
    return "COLLAPSE" if (norm > 0.5 or unique < 0.5 * k) else "OK"


def test_healthy_capacity_passes():
    floor = 1.0 - K / N
    assert guard(floor + 1e-6, 255) == "OK"


def test_collision_above_half_capacity_collapses():
    floor = 1.0 - K / N
    assert guard(floor + 0.5 * K / N + 1e-6, 200) == "COLLAPSE"


def test_too_few_unique_codes_collapse():
    floor = 1.0 - K / N
    assert guard(floor, 127) == "COLLAPSE"
    assert guard(floor, 129) == "OK"
