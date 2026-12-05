"""Issue #686: collaborative positives come from the user-based Swing score."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import quasid  # noqa: E402


def frame(rows):
    return pd.DataFrame(rows, columns=["user", "history", "seen_history", "target"])


def row(user, items, target=None):
    values = [int(x) for x in items]
    return {"user": user, "history": values, "seen_history": values,
            "target": int(target if target is not None else values[-1])}


def reference_scores(users, alpha=1.0):
    """The paper's Eq. (2), computed independently from user -> item sets."""
    item_users = {}
    for user, items in users.items():
        for item in items:
            item_users.setdefault(item, set()).add(user)
    candidates = set()
    for items in users.values():
        ordered = sorted(items)
        for a in range(len(ordered)):
            for b in range(a + 1, len(ordered)):
                candidates.add((ordered[a], ordered[b]))
    out = {}
    for i, j in candidates:
        common = sorted(item_users[i] & item_users[j])
        if len(common) < 2:
            continue
        score = 0.0
        for a, u in enumerate(common):
            for v in common[a + 1:]:
                overlap = len(users[u] & users[v])
                score += (1.0 / math.sqrt(len(users[u]))) * (
                    1.0 / math.sqrt(len(users[v]))) / (alpha + overlap)
        out[(i, j)] = score
    return out


def test_single_user_cooccurrence_has_no_swing_pair():
    table = frame([row(1, [10, 11, 12, 13])])
    scores = quasid.swing_scores(table)
    # One user cannot form a user-item-user swing; the old ordered co-occurrence
    # path would still have returned all six pairs.
    assert scores == []
    assert quasid.swing_pairs(table).shape == (0, 2)


def test_two_users_shared_pair_gets_the_paper_score():
    table = frame([row(1, [10, 11, 12]), row(2, [10, 11])])
    scores = {(i, j): score for score, i, j in quasid.swing_scores(table)}
    expected = (1.0 / math.sqrt(3.0)) * (1.0 / math.sqrt(2.0)) / (1.0 + 2)
    assert set(scores) == {(10, 11)}
    assert abs(scores[(10, 11)] - expected) < 1e-12


def test_two_candidates_with_different_support_are_ranked():
    table = frame([row(1, [10, 11, 12, 13]), row(2, [10, 11]),
                   row(3, [10, 12, 13])])
    ordered = quasid.swing_scores(table)
    scores = {(i, j): score for score, i, j in ordered}
    assert scores[(10, 11)] > scores[(10, 12)]
    # Descending score, then item ids ascending for ties.
    for a in range(len(ordered) - 1):
        s1, i1, j1 = ordered[a]
        s2, i2, j2 = ordered[a + 1]
        assert (s1, -i1, -j1) >= (s2, -i2, -j2)


def test_repeated_history_prefix_is_one_user_relation():
    one = frame([row(1, [10, 11]), row(1, [10, 11, 12]), row(2, [10, 11])])
    two = frame([row(1, [10, 11, 12]), row(2, [10, 11])])
    assert quasid.swing_scores(one) == quasid.swing_scores(two)


def test_scores_match_the_independent_swing_reference():
    table = frame([row(1, [10, 11, 12, 13]), row(2, [10, 11, 14]),
                   row(3, [10, 12, 13, 15]), row(4, [11, 12, 15]),
                   row(5, [10, 13, 14])])
    users = {1: {10, 11, 12, 13}, 2: {10, 11, 14}, 3: {10, 12, 13, 15},
             4: {11, 12, 15}, 5: {10, 13, 14}}
    expected = reference_scores(users)
    got = {(i, j): score for score, i, j in quasid.swing_scores(table)}
    assert set(got) == set(expected)
    for key in expected:
        assert abs(got[key] - expected[key]) < 1e-12
