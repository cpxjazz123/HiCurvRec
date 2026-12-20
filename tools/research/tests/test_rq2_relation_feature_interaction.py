"""TDD contract tests for issue #1205: purchase-relation feature interaction analysis."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tools.research.rq2_relation_feature_interaction import (
    FEATURE_NAMES,
    MIN_GROUP_TARGETS,
    MODEL_ORDER,
    MOTIF_PAIRS,
    assign_feature_groups,
    bootstrap_group_means,
    fit_feature_thresholds,
    fixed_target_interaction_fit,
    group_heterogeneity_wald,
    holm_adjust,
    interaction_effect_summary,
    load_model_hits,
    make_target_cluster_bootstrap,
    pairwise_group_summary,
    summarize_group_recalls,
    validate_official_hit_counts,
)


def _write_npz(path: Path, rows, targets, hits):
    np.savez(
        path,
        global_row=np.asarray(rows, dtype=np.int64),
        target_item=np.asarray(targets, dtype=np.int64),
        hit_top10=np.asarray(hits, dtype=bool),
        target_rank=np.where(np.asarray(hits, dtype=bool), 0, -1).astype(np.int32),
    )


def test_feature_schema_and_train_only_thresholds():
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
    n = 100
    train = np.zeros((n, 8), dtype=np.float64)
    # semantic: no zero, known quartiles
    train[:, 0] = np.arange(n, dtype=float) / 100.0 + 0.01
    # category: zero mass + positive values
    train[:20, 1] = 0.0
    train[20:, 1] = np.linspace(0.1, 1.0, 80)
    # brand: binary + missing
    train[:45, 2] = 0.0
    train[45:90, 2] = 1.0
    train[90:, 2] = np.nan
    # price: zero + positive
    train[:10, 3] = 0.0
    train[10:, 3] = np.linspace(0.2, 2.0, 90)
    # lift: zeros + heavy tail positive
    train[:50, 4] = 0.0
    train[50:, 4] = np.expm1(np.linspace(0.1, 3.0, 50))
    # jaccard: zeros + positive
    train[:70, 5] = 0.0
    train[70:, 5] = np.linspace(0.05, 0.8, 30)
    # next distribution: zeros + positive
    train[:30, 6] = 0.0
    train[30:, 6] = np.linspace(0.01, 0.9, 70)
    # directionality: zeros + positive
    train[:60, 7] = 0.0
    train[60:, 7] = np.linspace(0.001, 0.5, 40)

    specs = fit_feature_thresholds(train)
    assert set(specs) == set(FEATURE_NAMES)
    # zero isolation and train-only quantile boundaries
    assert specs["category_distance"]["kind"] == "continuous"
    assert specs["category_distance"]["has_zero"] is True
    expected_cat = np.quantile(train[20:, 1], [0.25, 0.5, 0.75])
    assert np.allclose(specs["category_distance"]["thresholds"], sorted(set(expected_cat)))
    assert specs["copurchase_lift"]["transform"] == "log1p"
    assert specs["copurchase_lift"]["has_zero"] is True
    assert np.allclose(
        specs["copurchase_lift"]["thresholds"],
        sorted(set(np.quantile(np.log1p(train[50:, 4]), [0.25, 0.5, 0.75]))),
    )
    assert specs["brand_same"]["kind"] == "categorical"
    assert specs["brand_same"]["categories"] == [0.0, 1.0]
    assert specs["semantic_cosine"]["has_zero"] is False
    assert specs["semantic_cosine"]["zero_isolated"] is True
    assert len(specs["semantic_cosine"]["thresholds"]) == 3
    # missing count is train-derived
    assert specs["brand_same"]["missing_train"] == 10

    # Assignment reads only frozen train thresholds; changing test values cannot
    # change thresholds, and exact zero/missing groups are preserved.
    test_a = np.array([[0.0, 0.0, np.nan, 0.0, 0.0, 0.0, 0.0, 0.0]] * 8)
    test_b = test_a.copy()
    test_b[0, 0] = 0.99
    labels_a = [assign_feature_groups(test_a[:, i], specs[name], name)[0] for i, name in enumerate(FEATURE_NAMES)]
    labels_b = [assign_feature_groups(test_b[:, i], specs[name], name)[0] for i, name in enumerate(FEATURE_NAMES)]
    assert labels_a[0] == "zero"
    assert labels_a[1] == "zero"
    assert labels_a[2] == "missing"
    assert labels_a[4] == "zero"
    assert labels_b[0] in {"Q1", "Q2", "Q3", "Q4"}
    assert labels_a[3] == "zero"
    assert labels_a[5] == "zero"
    assert labels_a[6] == "zero"
    assert labels_a[7] == "zero"


def test_duplicate_quantile_boundaries_are_merged_and_named_deterministically():
    train = np.zeros((40, 8), dtype=np.float64)
    # all nonzero category values equal -> no quantile boundary, single nonzero group
    train[:20, 1] = 0.0
    train[20:, 1] = 0.5
    train[:, 0] = np.linspace(0.01, 0.4, 40)
    train[:, 2] = 1.0
    train[:, 3] = np.linspace(0.1, 0.9, 40)
    train[:, 4] = np.linspace(1.0, 5.0, 40)
    train[:, 5] = np.linspace(0.01, 0.3, 40)
    train[:, 6] = np.linspace(0.01, 0.3, 40)
    train[:, 7] = np.linspace(0.01, 0.3, 40)
    specs = fit_feature_thresholds(train)
    spec = specs["category_distance"]
    assert spec["thresholds"] == []
    labels = assign_feature_groups(np.array([0.0, 0.5, np.nan]), spec, "category_distance")
    assert labels.tolist() == ["zero", "nonzero", "missing"]


def test_input_alignment_and_official_hit_conservation(tmp_path):
    targets = np.array([3, 3, 5, 7, 7], dtype=np.int64)
    hits_by_model = {}
    for idx, model in enumerate(MODEL_ORDER):
        hit = np.zeros(5, dtype=bool)
        hit[idx % 5] = True
        hits_by_model[model] = hit
        _write_npz(
            tmp_path / f"{model}_top10_hits.npz",
            np.arange(5),
            targets,
            hit,
        )
    hits, target_item, audit = load_model_hits(tmp_path, targets)
    assert np.array_equal(target_item, targets)
    assert audit["n_events"] == 5
    assert audit["global_row_contiguous"] is True
    assert all(hits[model].sum() == 1 for model in MODEL_ORDER)
    official = {
        "groups": {
            model: {
                "formal": {"layer_hits": {"full": 1}},
                "diagnostic_predictions": {"predicted_hit_at_10": 1},
            }
            for model in MODEL_ORDER
        }
    }
    checked = validate_official_hit_counts(
        {model: int(hits[model].sum()) for model in MODEL_ORDER}, official
    )
    assert checked["all_match"] is True

    # Corruption must fail loudly.
    bad_targets = targets.copy()
    bad_targets[1] = 99
    _write_npz(tmp_path / "p4_top10_hits.npz", np.arange(5), bad_targets, hits["p4"])
    with pytest.raises(ValueError):
        load_model_hits(tmp_path, targets)

    _write_npz(tmp_path / "p4_top10_hits.npz", np.arange(5) + 1, targets, hits["p4"])
    with pytest.raises(ValueError):
        load_model_hits(tmp_path, targets)

    # Restore alignment; official count mismatch must fail.
    _write_npz(tmp_path / "p4_top10_hits.npz", np.arange(5), targets, hits["p4"])
    bad_official = json.loads(json.dumps(official))
    bad_official["groups"]["p4"]["formal"]["layer_hits"]["full"] = 2
    with pytest.raises(ValueError):
        validate_official_hit_counts(
            {model: int(hits[model].sum()) for model in MODEL_ORDER}, bad_official
        )


def test_group_recall_conservation_and_pairwise_discordant_counts():
    groups = np.array(["low", "low", "high", "high", "missing"], dtype=object)
    hits = {
        "p4": np.array([1, 0, 1, 1, 0], dtype=bool),
        "k13": np.array([0, 0, 1, 0, 1], dtype=bool),
        "c4": np.array([0, 1, 0, 1, 0], dtype=bool),
        "full_graph": np.array([1, 0, 1, 0, 0], dtype=bool),
        "tiger": np.array([0, 0, 0, 0, 0], dtype=bool),
        "uniform_fusion": np.array([1, 0, 1, 1, 0], dtype=bool),
        "task_fusion": np.array([1, 0, 1, 1, 0], dtype=bool),
    }
    summary = summarize_group_recalls(groups, hits, MODEL_ORDER)
    assert summary["n_events"] == 5
    assert sum(row["n"] for row in summary["groups"].values()) == 5
    for model in MODEL_ORDER:
        total = sum(row["model_hits"][model] for row in summary["groups"].values())
        assert total == summary["overall"]["model_hits"][model]
    assert summary["overall"]["model_recall10"]["p4"] == 3 / 5
    pair = pairwise_group_summary(groups, hits, "p4", "k13")
    row_low = pair["groups"]["low"]
    assert row_low["n"] == 2
    assert row_low["m_only"] == 1 and row_low["n_only"] == 0
    assert row_low["both"] == 0 and row_low["neither"] == 1
    assert row_low["mean_diff"] == 0.5
    row_high = pair["groups"]["high"]
    assert row_high["m_only"] == 1 and row_high["n_only"] == 0
    assert row_high["both"] == 1 and row_high["neither"] == 0
    assert row_high["mean_diff"] == 0.5
    row_missing = pair["groups"]["missing"]
    assert row_missing["m_only"] == 0 and row_missing["n_only"] == 1
    assert row_missing["mean_diff"] == -1.0
    for row in pair["groups"].values():
        assert row["m_only"] + row["n_only"] + row["both"] + row["neither"] == row["n"]


def test_holm_adjustment_handles_missing_and_monotonicity():
    adjusted = holm_adjust([0.01, 0.04, 0.03, None])
    assert adjusted[0] == pytest.approx(0.03)
    assert adjusted[1] == pytest.approx(0.06)
    assert adjusted[2] == pytest.approx(0.06)
    assert adjusted[3] is None
    assert all(v is None or 0.0 <= v <= 1.0 for v in adjusted)


def test_synthetic_common_difficulty_vs_relative_advantage_interaction():
    # 100 target clusters, each target has two events: one low and one high group.
    targets = np.repeat(np.arange(100, dtype=np.int64), 2)
    groups = np.tile(np.array(["low", "high"], dtype=object), 100)
    # Common difficulty: both models fail on low, both hit on high -> D=0.
    common_diff = np.tile(np.array([0.0, 0.0]), 100)
    common_wald = group_heterogeneity_wald(
        common_diff, groups, targets, ["low", "high"]
    )
    assert common_wald["estimable"] is True
    assert common_wald["wald_stat"] == pytest.approx(0.0, abs=1e-12)
    assert common_wald["raw_p"] > 0.99
    assert common_wald["group_means"]["low"] == pytest.approx(0.0)
    assert common_wald["group_means"]["high"] == pytest.approx(0.0)

    # Relative advantage changes: m beats n on high, n beats m on low -> D=+1/-1.
    interaction_diff = np.tile(np.array([-1.0, 1.0]), 100)
    summary = interaction_effect_summary(
        interaction_diff,
        groups,
        targets,
        ["low", "high"],
        n_bootstrap=100,
        bootstrap_seed=7,
    )
    assert summary["estimable"] is True
    assert summary["range_pp"] == pytest.approx(200.0)
    assert summary["raw_p"] < 1e-10
    assert summary["ci_low_pp"] <= summary["range_pp"] + 1e-9
    assert summary["range_pp"] <= summary["ci_high_pp"] + 1e-9


def test_bootstrap_group_means_uses_target_clusters_and_is_reproducible():
    targets = np.repeat(np.arange(20, dtype=np.int64), 2)
    groups = np.tile(np.array(["low", "high"], dtype=object), 20)
    values = np.tile(np.array([0.0, 1.0]), 20)
    boot = make_target_cluster_bootstrap(targets, n_bootstrap=50, seed=11)
    first = bootstrap_group_means(
        values,
        groups,
        targets,
        ["low", "high"],
        bootstrap_weights=boot["weights"],
        cluster_ids=boot["cluster_ids"],
    )
    second = bootstrap_group_means(
        values,
        groups,
        targets,
        ["low", "high"],
        bootstrap_weights=boot["weights"],
        cluster_ids=boot["cluster_ids"],
    )
    assert first["means"].shape == (50, 2)
    assert np.allclose(first["means"], second["means"])
    assert first["point_means"]["low"] == pytest.approx(0.0)
    assert first["point_means"]["high"] == pytest.approx(1.0)


def test_fixed_target_slope_controls_target_baseline_and_drops_nonvarying_targets():
    rng = np.random.default_rng(0)
    targets = []
    features = []
    controls = []
    outcomes = []
    control_names = ["c1", "c2", "c3"]
    control_beta = np.array([0.2, -0.1, 0.05])
    for target in range(50):
        # Within-target feature variation around a target-specific offset;
        # target offset is strongly correlated with the target baseline outcome.
        target_offset = float(target)
        baseline = 5.0 * target_offset
        target_controls = rng.normal(size=(4, 3))
        for j in range(4):
            f = target_offset + (j - 1.5)
            controls.append(target_controls[j].tolist())
            features.append(f)
            targets.append(target)
            outcomes.append(
                baseline
                + 0.5 * f
                + float(target_controls[j] @ control_beta)
                + rng.normal(0, 1e-4)
            )
    # Add a target with no within-target feature variation: must be excluded.
    for _ in range(3):
        features.append(123.0)
        controls.append([0.0, 0.0, 0.0])
        targets.append(999)
        outcomes.append(100.0)
    fit = fixed_target_interaction_fit(
        np.asarray(outcomes),
        np.asarray(features),
        np.asarray(targets, dtype=np.int64),
        np.asarray(controls, dtype=np.float64),
    )
    assert fit["estimable"] is True
    assert fit["n_targets"] == 50
    assert fit["n_events"] == 200
    assert fit["beta_feature"] == pytest.approx(0.5, abs=1e-3)
    assert fit["ci_low"] < fit["beta_feature"] < fit["ci_high"]
    # Naive regression ignoring target FE would be badly biased by target offsets.
    X_naive = np.column_stack([np.asarray(features), np.asarray(controls)])
    beta_naive = np.linalg.lstsq(X_naive, np.asarray(outcomes), rcond=None)[0][0]
    assert abs(beta_naive - 0.5) > 1.0

    # No target has within-target variation -> not estimable.
    no_var = fixed_target_interaction_fit(
        np.arange(8, dtype=float),
        np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]),
        np.repeat(np.arange(4, dtype=np.int64), 2),
        np.ones((8, 1), dtype=float) * np.arange(8)[:, None],
    )
    assert no_var["estimable"] is False
    assert no_var["n_targets"] == 0
    assert no_var["raw_p"] is None
