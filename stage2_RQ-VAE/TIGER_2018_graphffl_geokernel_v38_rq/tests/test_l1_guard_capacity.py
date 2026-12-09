"""Issue #967: capacity-aware L1 guard (COLLAPSE if L1_unique < K/2 or L1_norm < 0.5)."""
from __future__ import annotations

import numpy as np

K = 256


def capacity_guard(codes):
    counts = np.bincount(np.asarray(codes, dtype=np.int64), minlength=K).astype(np.float64)
    total = counts.sum()
    unique = int((counts > 0).sum())
    p = counts[counts > 0] / total
    l1_norm = float(-(p * np.log(p)).sum() / np.log(K))
    return {"unique": unique, "l1_norm": l1_norm,
            "verdict": "COLLAPSE" if unique < 0.5 * K or l1_norm < 0.5 else "OK"}


def test_healthy_codes_pass():
    rng = np.random.default_rng(0)
    result = capacity_guard(rng.integers(0, K, size=9922))
    assert result["verdict"] == "OK"


def test_collapsed_uniques_are_rejected():
    codes = np.zeros(9922, dtype=np.int64); codes[:20] = np.arange(20)
    assert capacity_guard(codes)["verdict"] == "COLLAPSE"


def test_low_entropy_is_rejected():
    codes = np.zeros(9922, dtype=np.int64); codes[:200] = np.arange(200)
    result = capacity_guard(codes)
    assert result["unique"] >= 0.5 * K and result["verdict"] == "COLLAPSE"
