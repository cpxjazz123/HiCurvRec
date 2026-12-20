"""TDD contract tests for the redesigned RQ2 purchase-relation preference analysis."""
from __future__ import annotations

import numpy as np

from tools.research.rq2_relation_preference import (
    FEATURE_NAMES,
    category_path_distance,
    cluster_model_recall,
    copurchase_lift,
    neighbor_jaccard,
    next_dist_similarity,
    price_abs_log_ratio,
    stratified_paired_permutation_p,
    transition_directionality,
    unique_hit_distribution,
)


def test_feature_schema_is_exact_eight_features():
    assert FEATURE_NAMES == (
        "semantic_cosine",
        "category_distance",
        "brand_same",
        "price_log_ratio",
        "copurchase_lift",
        "neighbor_jaccard",
        "next_dist_similarity",
        "transition_directionality",
    )


def test_metadata_pair_features():
    assert category_path_distance(["Musical Instruments", "A"], ["Musical Instruments", "A"]) == 0.0
    value = category_path_distance(
        ["Musical Instruments", "A", "x"], ["Musical Instruments", "B"]
    )
    assert abs(value - (3.0 + 2.0 - 2.0) / (3.0 + 2.0)) < 1e-12
    assert category_path_distance(None, ["Musical Instruments"]) is None
    # absolute log ratio: log(20/10)=log(2)
    assert abs(price_abs_log_ratio(10.0, 20.0) - np.log(2.0)) < 1e-12
    assert price_abs_log_ratio(10.0, 10.0) == 0.0
    assert price_abs_log_ratio(None, 10.0) is None


def test_basket_lift_jaccard_and_transition_features():
    assert copurchase_lift(0, 100, 10, 20) == 0.0
    assert abs(copurchase_lift(5, 100, 10, 20) - 5 * 100 / (10 * 20)) < 1e-12
    neighbors = {0: {1, 2}, 1: {0, 2, 3}, 2: {0, 1}, 3: {1}}
    assert neighbor_jaccard(0, 1, neighbors) > 0.0
    assert abs(neighbor_jaccard(0, 1, neighbors) - 1 / 4) < 1e-12
    assert neighbor_jaccard(0, 9, neighbors) == 0.0
    counts = {(0, 1): 3, (1, 0): 1}
    sources = {0: 4, 1: 2}
    assert abs(transition_directionality(counts, sources, 0, 1) - abs(3 / 4 - 1 / 2)) < 1e-12


def test_next_distribution_js_similarity_bounds():
    p = {0: 0.5, 1: 0.5}
    q = {0: 0.5, 1: 0.5}
    r = {2: 0.5, 3: 0.5}
    assert abs(next_dist_similarity(p, q) - 1.0) < 1e-12
    assert abs(next_dist_similarity(p, r) - 0.0) < 1e-9
    mid = {0: 0.75, 1: 0.25}
    value = next_dist_similarity(p, mid)
    assert 0.0 < value < 1.0


def test_stratified_paired_permutation_detects_consistent_effect():
    diff = np.array([1] * 20 + [0] * 30, dtype=np.int8)
    strata = np.array([0] * 25 + [1] * 25, dtype=np.int64)
    p_strong = stratified_paired_permutation_p(
        diff, strata, n_perm=2000, seed=42
    )
    assert p_strong < 0.01
    p_zero = stratified_paired_permutation_p(
        np.zeros(50, dtype=np.int8), strata, n_perm=500, seed=42
    )
    assert p_zero == 1.0


def test_cluster_recall_and_unique_hit_distribution():
    models = ["p4", "k13"]
    hits = {
        "p4": np.array([1, 1, 0, 0], dtype=bool),
        "k13": np.array([0, 1, 1, 0], dtype=bool),
    }
    clusters = np.array([0, 0, 1, 1], dtype=np.int64)
    recall = cluster_model_recall(hits, clusters, 2)
    assert recall[0]["n"] == 2
    assert recall[0]["models"]["p4"]["hits"] == 2
    assert recall[0]["models"]["p4"]["recall10"] == 1.0
    assert recall[1]["models"]["k13"]["recall10"] == 0.5
    unique = unique_hit_distribution(hits, models, clusters, 2)
    assert unique["p4"]["unique_total"] == 1
    assert unique["p4"]["by_cluster"] == {0: 1, 1: 0}
    assert unique["k13"]["unique_total"] == 1
    assert unique["k13"]["by_cluster"] == {0: 0, 1: 1}
