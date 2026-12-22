from __future__ import annotations

import json

import numpy as np

from tools.research.sid_ranking_surrogate import cli as C
from tools.research.sid_ranking_surrogate import models as M


def test_assemble_feature_matrix_handles_missing_values_and_groups():
    payload = {
        "feature_groups": {
            "structural": ["a", "b"],
            "behavior": ["c"],
            "sequence": ["d"],
        },
        "candidates": {
            "sid_b": {
                "features": {"a": 1.0, "b": None, "c": 0.5, "d": 2.0},
                "family": "fam1",
                "cv_group": "g1",
            },
            "sid_a": {
                "features": {"a": 2.0, "b": 3.0, "c": None, "d": 4.0},
                "family": "fam2",
                "cv_group": "g2",
            },
        },
    }
    sids, names, X, groups, families = C.assemble_feature_matrix(
        payload, selected_groups=["structural", "sequence"]
    )
    assert sids == ["sid_a", "sid_b"]
    assert names == ["a", "b", "d"]
    assert X.shape == (2, 3)
    assert np.isnan(X[1, 1])
    assert groups == ["g2", "g1"]
    assert families == ["fam2", "fam1"]


def test_fixture_demo_executes_training_and_writes_loadable_model(tmp_path):
    demo = C.run_fixture_demo(tmp_path, feature_groups=None, n_boot=5)
    assert demo["schema"] == "genrec.sid_ranking_surrogate.fixture_demo/1"
    assert "synthetic_pipeline_fixture" in demo["evidence_scope"]
    assert demo["fixture"]["n_candidates"] >= 20
    assert demo["variants"]["pairwise_balanced_all"]["oof_metrics"]["kendall_tau_b"] is not None
    assert demo["variants"]["pairwise_hard_all"]["oof_metrics"]["pairwise_accuracy"] is not None
    assert demo["replay"]["label_peeking_allowed"] is False
    assert (tmp_path / "FIXTURE_DEMO.json").is_file()
    assert (tmp_path / "fixture_demo_model.json").is_file()
    model, payload = M.load_model(tmp_path / "fixture_demo_model.json")
    assert payload["feature_names"]
    assert demo["evidence_scope"] in payload["evidence_scope"]
    # Scoring path with the fixture model must run on a single candidate feature row.
    row = np.zeros((1, len(payload["feature_names"])))
    score = model.predict(row)
    assert np.isfinite(score).all()
