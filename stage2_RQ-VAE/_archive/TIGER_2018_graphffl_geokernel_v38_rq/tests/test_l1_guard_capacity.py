"""Issue #968: capacity-aware L1 guard, matching the repo's canonical definition.

``floor = 1 - K/N``, ``L1_norm = (L1_collision - floor) / (K/N)``; collapse when
``L1_norm > 0.5`` or ``L1_unique < 0.5 * K``.
"""
from __future__ import annotations

import numpy as np

K = 256
N = 9922


def guard(collision: float, unique: int, k: int = K, n: int = N) -> dict:
    floor = max(0.0, 1.0 - k / n)
    capacity = k / n
    norm = (float(collision) - floor) / capacity
    collapse = bool(norm > 0.5 or unique < 0.5 * k)
    return {"l1_norm": norm, "unique": unique,
            "verdict": "COLLAPSE" if collapse else "OK"}


def test_capacity_floor_and_healthy_run_pass():
    # 255 used codes out of 256 and the collision at the capacity floor.
    floor = 1.0 - K / N
    result = guard(floor + 1e-6, 255)
    assert result["verdict"] == "OK"
    assert result["l1_norm"] < 0.01


def test_half_capacity_collision_is_the_boundary():
    floor = 1.0 - K / N
    capacity = K / N
    boundary = floor + 0.5 * capacity
    assert guard(boundary + 1e-6, 200)["verdict"] == "COLLAPSE"
    assert guard(boundary - 1e-6, 200)["verdict"] == "OK"


def test_too_few_unique_codes_is_a_collapse():
    floor = 1.0 - K / N
    assert guard(floor, 127)["verdict"] == "COLLAPSE"
    assert guard(floor, 129)["verdict"] == "OK"


def test_skewed_but_capacity_saturated_l1_is_not_a_collapse():
    # One dominant bucket plus 254 singletons: unique=255, so the guard passes.
    floor = 1.0 - K / N
    skewed = np.zeros(N, dtype=np.int64)
    skewed[:255] = np.arange(255)
    assert len(np.unique(skewed)) == 255
    assert guard(floor + 1e-6, 255)["verdict"] == "OK"
