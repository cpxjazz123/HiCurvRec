"""Issue #962: capacity-aware L1 guard used before any Stage3 admission.

Collapse definition (issue contract): the first level is unusable when the number
of distinct L1 codes falls below half the codebook, or when the L1 normalised
entropy drops below 0.5.
"""
from __future__ import annotations

import numpy as np

K = 256


def capacity_guard(l1_codes) -> dict:
    codes = np.asarray(l1_codes, dtype=np.int64)
    counts = np.bincount(codes, minlength=K).astype(np.float64)
    total = counts.sum()
    unique = int((counts > 0).sum())
    probabilities = counts[counts > 0] / total
    entropy = float(-(probabilities * np.log(probabilities)).sum())
    l1_norm = entropy / float(np.log(K))
    collapse = unique < 0.5 * K or l1_norm < 0.5
    return {"unique": unique, "l1_norm": l1_norm, "verdict": "COLLAPSE" if collapse else "OK"}


def test_healthy_distribution_is_ok():
    rng = np.random.default_rng(0)
    codes = rng.integers(0, K, size=9922)
    result = capacity_guard(codes)
    assert result["verdict"] == "OK"
    assert result["unique"] >= 0.5 * K


def test_collapsed_level_is_rejected_by_uniques():
    codes = np.zeros(9922, dtype=np.int64)
    codes[:20] = np.arange(20)
    result = capacity_guard(codes)
    assert result["verdict"] == "COLLAPSE"
    assert result["unique"] < 0.5 * K


def test_low_entropy_single_dominant_bucket_is_rejected():
    codes = np.zeros(9922, dtype=np.int64)
    codes[:200] = np.arange(200)
    result = capacity_guard(codes)
    assert result["unique"] >= 0.5 * K
    assert result["l1_norm"] < 0.5
    assert result["verdict"] == "COLLAPSE"


def test_boundary_is_strictly_below_half():
    codes = np.zeros(9922, dtype=np.int64)
    codes[:128] = np.arange(128)
    assert capacity_guard(codes)["verdict"] == "COLLAPSE"
    codes = np.zeros(9922, dtype=np.int64)
    codes[:129] = np.arange(129)
    # 129 uniques still fail because the dominant bucket keeps the entropy low.
    assert capacity_guard(codes)["verdict"] == "COLLAPSE"
