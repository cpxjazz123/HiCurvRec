"""TDD contract tests for the RQ3 multigranularity Experiment-3 aggregation."""
from __future__ import annotations

from tools.research.rq3_multigranularity_exp3 import (
    COMPARISONS,
    build_comparisons,
    build_report_markdown,
    reference_reuse_decision,
)

METRIC_KEYS = ("R@5", "R@10", "NDCG@5", "NDCG@10")


def _metrics(r5: float, r10: float, n5: float, n10: float) -> dict:
    return {
        "R@5": r5,
        "R@10": r10,
        "NDCG@5": n5,
        "NDCG@10": n10,
        "n_eval": 24772,
    }


def test_reference_reuse_requires_both_target_sha_and_digest_equality():
    same = reference_reuse_decision(
        "sha", "digest", "sha", "digest"
    )
    assert same["reuse"] is True
    different_sha = reference_reuse_decision(
        "sha-new", "digest", "sha", "digest"
    )
    assert different_sha["reuse"] is False
    assert "sha" in different_sha["reason"].lower()
    different_digest = reference_reuse_decision(
        "sha", "digest-new", "sha", "digest"
    )
    assert different_digest["reuse"] is False
    assert "digest" in different_digest["reason"].lower()


def test_build_comparisons_covers_required_relationships_and_deltas():
    group_results = {
        "A": {"formal": _metrics(0.10, 0.12, 0.08, 0.09)},
        "B": {"formal": _metrics(0.09, 0.11, 0.07, 0.08)},
        "C": {"formal": _metrics(0.10, 0.13, 0.08, 0.10)},
        "D": {"formal": _metrics(0.09, 0.14, 0.07, 0.105)},
    }
    comparisons = build_comparisons(group_results)
    assert list(comparisons) == list(COMPARISONS)
    assert set(comparisons) == {"C_vs_A", "D_vs_B", "D_vs_C", "D_vs_A"}
    for key, row in comparisons.items():
        assert set(row) == {
            "name",
            "direction",
            "candidate",
            "baseline",
            "n_eval_equal",
            "metrics",
        }
        assert row["n_eval_equal"] is True
        assert set(row["metrics"]) == set(METRIC_KEYS)
        for metric in METRIC_KEYS:
            assert "delta_pp" in row["metrics"][metric]
    c_vs_a = comparisons["C_vs_A"]
    assert c_vs_a["candidate"] == "C" and c_vs_a["baseline"] == "A"
    assert abs(
        c_vs_a["metrics"]["R@10"]["delta_pp"] - 1.0
    ) < 1e-9
    assert c_vs_a["metrics"]["R@10"]["expected_direction_met"] is True
    d_vs_b = comparisons["D_vs_B"]
    assert abs(d_vs_b["metrics"]["R@10"]["delta_pp"] - 3.0) < 1e-9
    d_vs_c = comparisons["D_vs_C"]
    assert abs(d_vs_c["metrics"]["R@10"]["delta_pp"] - 1.0) < 1e-9


def test_report_includes_main_table_all_expected_rows_and_negative_results():
    groups = {}
    for name in ("A", "B", "C", "D"):
        groups[name] = {
            "label": f"label-{name}",
            "space": "euclidean",
            "relation_supervision": name in ("C", "D"),
            "formal": {
                **_metrics(0.0836, 0.1041, 0.0694, 0.0760),
                "n_eval": 24772,
            },
        }
    comparisons = build_comparisons(groups)
    report = build_report_markdown(
        groups,
        comparisons,
        reference_audit={
            "reference_euclidean": {
                "variant": "v3",
                "reuse_directly": False,
                "reason": "sha differs",
            },
            "reference_hyperbolic": {
                "variant": "rq3_hyperbolic",
                "reuse_directly": False,
                "reason": "sha differs",
            },
        },
    )
    for required in (
        "| A |",
        "| B |",
        "| C |",
        "| D |",
        "R@5",
        "R@10",
        "N@5",
        "N@10",
        "C_vs_A",
        "D_vs_B",
        "D_vs_C",
        "D_vs_A",
        "reference_euclidean",
        "reference_hyperbolic",
    ):
        assert required in report
    assert "0.0836" in report and "0.1041" in report
