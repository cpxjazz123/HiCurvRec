from __future__ import annotations

import json
import math

import numpy as np
import pytest

from tools.research.sid_ranking_surrogate import features as F


def _write_sid(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows), encoding="utf-8")


def _make_table(tmp_path, codes, disambig=None):
    n = len(codes)
    rows = {}
    for i in range(n):
        value = [int(codes[i, 0]), int(codes[i, 1]), int(codes[i, 2])]
        if disambig is not None:
            value.append(int(disambig[i]))
        rows[str(i)] = value
    path = tmp_path / "item_sids.json"
    _write_sid(path, rows)
    return F.load_sid_table(path, n), path


def _assert_feature_dicts_close(a, b):
    assert set(a) == set(b)
    for key in a:
        if a[key] is None or b[key] is None:
            assert a[key] is None and b[key] is None, key
        else:
            assert math.isclose(float(a[key]), float(b[key]), rel_tol=1e-12, abs_tol=1e-12), key


def test_structural_and_gate_disambiguation_is_not_a_quantisation_layer(tmp_path):
    # Four items, two collide in first three codes; suffix makes the SID unique.
    codes = np.asarray(
        [
            [0, 0, 1],
            [0, 0, 1],
            [1, 2, 3],
            [2, 1, 0],
        ],
        dtype=np.int32,
    )
    disambig = np.asarray([768, 769, 768, 768], dtype=np.int64)
    table, _ = _make_table(tmp_path, codes, disambig=disambig)
    features, gate = F.structural_features(table)
    assert features["l3_utilization"] == 3 / 256.0
    assert features["gate_layer_utilization_min"] == 3 / 256.0
    assert features["collision_l3"] == 0.25
    assert features["disambig_distinct"] == 2.0
    assert features["full_sid_collision"] == 0.0
    assert features["disambig_unique_within_collision_group_frac"] == 1.0
    assert gate["gate_version"] == "issue1209.v1"
    # Utilization below 0.5 and collision above 0.4 must fail the gate.
    assert gate["gate_pass"] is False
    assert any("utilization" in r for r in gate["gate_fail_reasons"])
    high_collision_codes = np.zeros((4, 3), dtype=np.int32)
    high_collision_disambig = np.asarray([768, 769, 770, 771], dtype=np.int64)
    table_high, _ = _make_table(
        tmp_path / "high_collision",
        high_collision_codes,
        disambig=high_collision_disambig,
    )
    _, gate_high = F.structural_features(table_high)
    assert gate_high["gate_pass"] is False
    assert any("collision" in r for r in gate_high["gate_fail_reasons"])

    # Same first three codes but a duplicate disambiguation suffix is detected.
    table_dup, _ = _make_table(tmp_path / "dup", codes, disambig=np.asarray([1, 1, 1, 1]))
    features_dup, _ = F.structural_features(table_dup)
    assert features_dup["disambig_distinct"] == 1.0
    assert features_dup["full_sid_collision"] > features["full_sid_collision"]
    assert features_dup["gate_overall_collapse"] == features["gate_overall_collapse"]


def test_load_sid_table_rejects_malformed_inputs(tmp_path):
    valid = {str(i): [i % 3, 1, 2, 768] for i in range(4)}
    path = tmp_path / "ok.json"
    _write_sid(path, valid)
    F.load_sid_table(path, 4)

    # Missing item.
    path = tmp_path / "missing.json"
    _write_sid(path, {"0": [0, 0, 0], "1": [1, 1, 1]})
    with pytest.raises(F.InvalidSIDError):
        F.load_sid_table(path, 4)

    # Extra item.
    extra = dict(valid)
    extra["4"] = [0, 0, 0, 768]
    path = tmp_path / "extra.json"
    _write_sid(path, extra)
    with pytest.raises(F.InvalidSIDError):
        F.load_sid_table(path, 4)

    # Ragged row.
    ragged = dict(valid)
    ragged["2"] = [0, 1]
    path = tmp_path / "ragged.json"
    _write_sid(path, ragged)
    with pytest.raises(F.InvalidSIDError):
        F.load_sid_table(path, 4)

    # Illegal quantisation code (capacity is 256 per layer).
    illegal = dict(valid)
    illegal["2"] = [256, 1, 2, 768]
    path = tmp_path / "illegal.json"
    _write_sid(path, illegal)
    with pytest.raises(F.InvalidSIDError):
        F.load_sid_table(path, 4)

    # Non-integer / bool code.
    nonint = dict(valid)
    nonint["1"] = [True, 1, 2, 768]
    path = tmp_path / "nonint.json"
    _write_sid(path, nonint)
    with pytest.raises(F.InvalidSIDError):
        F.load_sid_table(path, 4)

    # Duplicate JSON key must fail instead of silently keeping the last value.
    path = tmp_path / "duplicate_key.json"
    path.write_text(
        '{"0": [0,0,0,768], "0": [1,1,1,768], "1": [1,1,1,768]}',
        encoding="utf-8",
    )
    with pytest.raises(F.InvalidSIDError):
        F.load_sid_table(path, 2)

    # Length other than 3 or 4.
    wrong_len = dict(valid)
    wrong_len["0"] = [0, 1, 2, 3, 4]
    path = tmp_path / "wrong_len.json"
    _write_sid(path, wrong_len)
    with pytest.raises(F.InvalidSIDError):
        F.load_sid_table(path, 4)


def _small_behavior(tmp_path, rows, disambig, sequences):
    table, path = _make_table(tmp_path, rows, disambig=disambig)
    context = F.build_behavior_context(
        sequences,
        n_items=len(rows),
        seed=7,
        holdout_user_fraction=0.25,
        pair_budget=20,
        fit_transition_budget=100,
        holdout_transition_budget=50,
    )
    return table, context, path


def test_feature_permutation_invariance_per_layer(tmp_path):
    rng = np.random.default_rng(123)
    n_items = 40
    codes = rng.integers(0, 8, size=(n_items, 3), dtype=np.int32)
    # Ensure all items have some next item sequence.
    sequences = [
        [int(x) for x in rng.integers(0, n_items, size=6)] for _ in range(24)
    ]
    disambig = np.arange(n_items, dtype=np.int64) + 768
    table, context, _ = _small_behavior(
        tmp_path, codes, disambig, sequences
    )
    groups_before, gate_before = F.extract_feature_groups(table, context)
    features_before = {k: dict(v) for k, v in groups_before.items()}

    # Consistent random bijection of code labels separately at each layer.
    permutations = [rng.permutation(256)[:256] for _ in range(3)]
    permuted_codes = np.stack(
        [permutations[layer][codes[:, layer]] for layer in range(3)], axis=1
    )
    unique_suffix = np.unique(disambig)
    suffix_map = {int(old): int(new) for old, new in zip(unique_suffix, rng.permutation(unique_suffix))}
    permuted_disambig = np.asarray([suffix_map[int(v)] for v in disambig], dtype=np.int64)
    table_perm, _ = _make_table(
        tmp_path / "perm", permuted_codes, disambig=permuted_disambig
    )
    groups_after, gate_after = F.extract_feature_groups(table_perm, context)
    for group in ("structural", "behavior", "sequence"):
        _assert_feature_dicts_close(features_before[group], groups_after[group])
    assert gate_before["gate_pass"] == gate_after["gate_pass"]
    assert gate_before["overall_collapse"] == pytest.approx(gate_after["overall_collapse"])


def test_behavior_mapping_alignment_and_key_order(tmp_path):
    # Items 0/1 form a very frequent next-purchase pair; item 2 is isolated.
    n_items = 10
    codes = np.asarray(
        [
            [0, 0, 0],
            [0, 0, 1],
            [1, 1, 1],
            [2, 2, 2],
            [3, 3, 3],
            [4, 4, 4],
            [5, 5, 5],
            [6, 6, 6],
            [7, 7, 7],
            [8, 8, 8],
        ],
        dtype=np.int32,
    )
    disambig = np.arange(n_items, dtype=np.int64) + 768
    sequences = []
    for _ in range(20):
        sequences.append([0, 1, 2, 3])
    for _ in range(20):
        sequences.append([4, 5, 6, 7])
    sequences.append([8, 9])
    table, context, path = _small_behavior(
        tmp_path, codes, disambig, sequences
    )
    features = F.behavior_features(table.codes, context)
    assert features["beh_support_mean_prefix"] >= 0.0
    # Reordered JSON keys map to the exact same item-id aligned table.
    payload = json.loads(path.read_text(encoding="utf-8"))
    reordered = {key: payload[key] for key in reversed(sorted(payload, key=int))}
    path2 = tmp_path / "reordered.json"
    path2.write_text(json.dumps(reordered), encoding="utf-8")
    table2 = F.load_sid_table(path2, n_items)
    assert table2.sha256 != table.sha256 or np.array_equal(table2.codes, table.codes)
    assert np.array_equal(table2.codes, table.codes)
    features2 = F.behavior_features(table2.codes, context)
    _assert_feature_dicts_close(features, features2)


def test_sequence_predictability_signal_and_invalid_sequences(tmp_path):
    # L1 class cycles deterministically 0 -> 1 -> 2 -> 0 for every user.
    n_items = 12
    codes = np.zeros((n_items, 3), dtype=np.int32)
    for item in range(n_items):
        codes[item, 0] = item // 4
        codes[item, 1] = item % 4
        codes[item, 2] = (item * 3) % 4
    sequences = []
    for user in range(30):
        offset = user % 4
        sequences.append(
            [
                offset,
                4 + offset,
                8 + offset,
                (offset + 1) % 4,
                4 + (offset + 1) % 4,
                8 + (offset + 1) % 4,
                (offset + 2) % 4,
                4 + (offset + 2) % 4,
                8 + (offset + 2) % 4,
            ]
        )
    context = F.build_behavior_context(
        sequences,
        n_items=n_items,
        seed=11,
        holdout_user_fraction=0.25,
        pair_budget=8,
        fit_transition_budget=400,
        holdout_transition_budget=200,
    )
    features = F.sequence_features(codes, context)
    assert features["seq_l1_accuracy"] > 0.8
    assert features["seq_l1_nll_gain_bits"] > 0.0
    assert features["seq_full_id_nll_bits"] >= 0.0
    with pytest.raises(ValueError):
        F.build_behavior_context([[0, n_items + 5]], n_items=n_items)
    with pytest.raises(ValueError):
        F.build_behavior_context([], n_items=n_items)
