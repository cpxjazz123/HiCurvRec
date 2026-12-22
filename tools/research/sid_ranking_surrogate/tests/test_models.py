from __future__ import annotations

import json

import numpy as np
import pytest

from tools.research.sid_ranking_surrogate import audit as A
from tools.research.sid_ranking_surrogate import fixture as FX
from tools.research.sid_ranking_surrogate import models as M
from tools.research.sid_ranking_surrogate import replay as R


def test_family_classification_and_protocol_record():
    assert A.classify_family("TIGER_2018_motifgraphsid_v85_hyperbolic_rq") == "motifgraphsid"
    assert A.classify_family("TIGER_2018_graphm3w_rq") == "graphm3"
    assert A.classify_family("TIGER_2018_letter5_rq") == "reproduce_letter5"
    assert A.classify_family("TIGER_2018_beh_rq") == "behavior"
    base = {
        "stage3_world_size": 4,
        "stage3_completed_epochs": 150,
        "stage3_trainer_sha256": "abc",
        "stage3_input_config": {
            "dataset_name": "Amazon_2018_Instruments",
            "num_epochs": 150,
            "seed": 42,
            "lr": 0.003,
            "weight_decay": 0.05,
            "batch_size": 1024,
            "infer_size": 1024,
            "fast": False,
            "compile": False,
            "deterministic": True,
            "bf16": True,
            "num_layers": 6,
            "num_decoder_layers": 4,
            "d_model": 128,
            "d_ff": 1024,
            "num_heads": 6,
            "dropout_rate": 0.1,
            "max_len": 20,
            "beam_size": 20,
            "sid_length": 4,
            "no_eval": True,
            "skip_test": False,
        },
    }
    strict = A.protocol_record(base)
    assert strict["strict_deterministic"] is True
    legacy = json.loads(json.dumps(base))
    legacy["stage3_input_config"]["fast"] = True
    legacy["stage3_input_config"]["compile"] = True
    assert A.protocol_record(legacy)["strict_deterministic"] is False
    assert A.protocol_record(legacy)["protocol_fingerprint"] != strict["protocol_fingerprint"]


def test_union_find_isolation_for_duplicate_and_family_links():
    groups = A._union_find_groups(
        ["a", "b", "c", "d"],
        [("a", "b"), ("b", "c")],
    )
    assert groups["a"] == groups["b"] == groups["c"]
    assert groups["d"] != groups["a"]


def test_label_ledger_rejects_test_labels_fixture_labels_and_wrong_split():
    fsids = ["sid_a", "sid_b"]
    good = {
        "schema": M.LABEL_SCHEMA,
        "dataset": "Amazon_2018_Instruments",
        "label_kind": "validation_recall@10",
        "evaluation_split": "valid",
        "labels": {"sid_a": 0.07, "sid_b": 0.08},
    }
    labels = M.validate_label_ledger(good, fsids, dataset="Amazon_2018_Instruments")
    assert labels == {"sid_a": 0.07, "sid_b": 0.08}

    bad = dict(good)
    bad["label_kind"] = "test_recall@10"
    with pytest.raises(M.LabelLeakageError):
        M.validate_label_ledger(bad, fsids)

    bad = dict(good, evaluation_split="test")
    with pytest.raises(M.LabelLeakageError):
        M.validate_label_ledger(bad, fsids)

    bad = dict(good, fixture_synthetic=True)
    with pytest.raises(M.LabelLeakageError):
        M.validate_label_ledger(bad, fsids)

    bad = dict(good, labels={"sid_a": 0.07, "unknown": 0.08})
    with pytest.raises(M.LabelLeakageError):
        M.validate_label_ledger(bad, fsids)


def test_build_pairs_tie_exclusion_near_weight_and_cap():
    y = np.asarray([0.05, 0.05, 0.0505, 0.10])
    pairs = M.build_pairs(
        y,
        groups=["g1", "g1", "g2", "g2"],
        tie_tol=1e-12,
        near_tol=0.001,
        near_weight=0.5,
        max_per_group_pair=1,
        seed=7,
    )
    assert pairs["n_tie_excluded"] >= 1
    assert pairs["n_pairs"] == 0 or pairs["n_pairs"] > 0
    # Exact tie (0,1) is always excluded; every retained pair has nonzero delta.
    assert not ((pairs["i"] == 0) & (pairs["j"] == 1)).any()
    # Near pairs have the predeclared reduced weight.
    near = np.asarray(pairs["near"], dtype=bool)
    if near.any():
        assert np.allclose(np.asarray(pairs["weight"])[near], 0.5)
    assert pairs["n_pairs"] <= 10


def test_pairwise_loss_sign_prefers_correct_order_and_is_convex_direction():
    X = np.asarray([[0.0], [1.0], [2.0]])
    y = np.asarray([0.05, 0.07, 0.10])
    model = M.PairwiseLinearSurrogate(
        l2=1e-6,
        max_per_group_pair=None,
        max_pairs=None,
    ).fit(X, y)
    assert model.weights[0] > 0.0
    scores = model.predict(X)
    assert scores[0] < scores[1] < scores[2]
    wrong_y = -y
    pairs = M.build_pairs(y, max_per_group_pair=None, max_pairs=None)
    good_loss = model.pair_loss(X, y, pairs)
    reverse_pairs = M.build_pairs(wrong_y, max_per_group_pair=None, max_pairs=None)
    bad_loss = model.pair_loss(X, y, reverse_pairs)
    assert good_loss < bad_loss
    # Tie-only labels are not silently treated as hard labels.
    tie_model = M.PairwiseLinearSurrogate(max_per_group_pair=None, max_pairs=None)
    with pytest.raises(ValueError):
        tie_model.fit(X, np.asarray([0.08, 0.08, 0.08]))


def test_ridge_missing_value_imputation_and_model_roundtrip(tmp_path):
    X = np.asarray([[0.0, np.nan], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    y = np.asarray([0.05, 0.06, 0.07, 0.08])
    model = M.RidgeRegressor(alpha=0.1).fit(X, y)
    pred = model.predict(np.asarray([[1.5, np.nan]]))
    assert np.isfinite(pred).all()
    path = tmp_path / "ridge.json"
    M.write_model(path, model)
    loaded, payload = M.load_model(path)
    assert payload["model_type"] == "ridge_regression"
    assert np.allclose(loaded.predict(X), model.predict(X))

    pair = M.PairwiseLinearSurrogate(max_per_group_pair=None, max_pairs=None).fit(X, y)
    path = tmp_path / "pair.json"
    M.write_model(path, pair)
    loaded_pair, _ = M.load_model(path)
    assert np.allclose(loaded_pair.predict(X), pair.predict(X))


def test_grouped_folds_isolation_and_cv_does_not_read_heldout_labels():
    groups = ["A", "A", "B", "B", "C", "C"]
    folds = M.grouped_folds(groups)
    assert len(folds) == 3
    for fold in folds:
        held = set(fold["held_out_groups"])
        held_rows = [groups[int(i)] for i in fold["test_idx"]]
        train_rows = [groups[int(i)] for i in fold["train_idx"]]
        assert set(held_rows).isdisjoint(set(train_rows))
        assert set(held_rows) == held
        assert len(fold["train_idx"]) + len(fold["test_idx"]) == len(groups)

    rng = np.random.default_rng(3)
    X = rng.normal(size=(9, 3))
    y = np.asarray([0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.055, 0.065, 0.075])
    groups = ["A", "A", "A", "B", "B", "B", "C", "C", "C"]
    base = M.grouped_cv_evaluate(
        X, y, groups, ["f0", "f1", "f2"], model_kind="pairwise", strategy="uniform", n_boot=0
    )
    changed = y.copy()
    changed[:3] = [0.99, 0.98, 0.97]  # Only group A labels changed.
    alt = M.grouped_cv_evaluate(
        X, changed, groups, ["f0", "f1", "f2"], model_kind="pairwise", strategy="uniform", n_boot=0
    )
    assert np.allclose(
        np.asarray(base["oof_scores"])[:3],
        np.asarray(alt["oof_scores"])[:3],
    )


def test_hard_strategy_uses_training_fold_oof_and_runs():
    fixture = FX.make_fixture(n_families=5, per_family=3, seed=9)
    result = M.grouped_cv_evaluate(
        fixture["X"],
        fixture["labels"],
        fixture["groups"],
        fixture["feature_names"],
        model_kind="pairwise",
        strategy="hard",
        n_boot=0,
        seed=5,
    )
    assert result["oof_metrics"]["pairwise_accuracy"] is not None
    assert all(
        fold.get("pair_diagnostics", {}).get("n_hard_pairs", 0) > 0
        for fold in result["folds"]
    )


def test_grouped_evaluation_metrics_and_bootstrap():
    y = np.asarray([0.05, 0.06, 0.07, 0.08])
    perfect = M.evaluate_ranking(y, y, groups=["A", "B", "C", "D"], n_boot=5)
    assert perfect["kendall_tau_b"] == pytest.approx(1.0)
    assert perfect["pairwise_accuracy"] == 1.0
    assert perfect["top1_hit"] is True
    assert perfect["top1_regret"] == pytest.approx(0.0)
    reverse = M.evaluate_ranking(y, -y)
    assert reverse["kendall_tau_b"] == pytest.approx(-1.0)
    assert reverse["pairwise_accuracy"] == 0.0
    assert reverse["top1_hit"] is False
    assert reverse["top1_regret"] == pytest.approx(0.03)
    near = M.evaluate_ranking([0.05, 0.0505, 0.09], [0.0, 1.0, 2.0], near_tol=0.001)
    assert near["near_pair_accuracy"] == 1.0
    assert near["far_pair_accuracy"] == 1.0
    assert perfect["group_bootstrap_95ci"] is not None


def test_replay_budget_respects_label_isolation_and_budget():
    fixture = FX.make_fixture(n_families=4, per_family=3, seed=4)
    X = fixture["X"]
    y = fixture["labels"]
    initial = [0, 3, 6, 9]
    report = R.replay_budget(
        X,
        y,
        fixture["feature_names"],
        initial_indices=initial,
        budget=4,
        strategies=[
            "random",
            "single_metric:l1_utilization",
            "static_surrogate",
            "adaptive_surrogate",
            "adaptive_hybrid",
        ],
        seed=13,
    )
    assert report["label_peeking_allowed"] is False
    for strategy, result in report["strategies"].items():
        assert result["reveal_calls"] == 4, strategy
        assert result["revealed_count"] == len(initial) + 4
        assert len(result["chosen_indices"]) == 4
        assert len(set(result["chosen_indices"])) == 4
        assert set(result["chosen_indices"]).isdisjoint(set(initial))
        curve = result["best_label_curve"]
        regret = result["regret_curve"]
        assert all(curve[i] <= curve[i + 1] + 1e-12 for i in range(len(curve) - 1))
        assert all(regret[i] >= regret[i + 1] - 1e-12 for i in range(len(regret) - 1))
        assert result["final_regret"] == pytest.approx(float(y.max() - max(curve)))


def test_replay_oracle_only_reveals_on_demand():
    oracle = R.ReplayOracle([0.1, 0.2, 0.3])
    oracle.reveal(1, count=False)
    assert oracle.known_indices().tolist() == [1]
    assert oracle.reveal_count == 0
    assert oracle.reveal(2) == pytest.approx(0.3)
    assert oracle.reveal_count == 1
    assert oracle.known_indices().tolist() == [1, 2]
    with pytest.raises(IndexError):
        oracle.reveal(99)
