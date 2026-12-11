"""Issue #1068: budgeted L3 calibration must preserve collision and L1/L2."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))
import v29_l3discrim as V29  # noqa: E402
import v28_l3posthoc as V28  # noqa: E402

V26_SID = ROOT / "results/stage2_RQ-VAE/_runs/stage2_rebind_62574305873c/TIGER_2018_graphrecip_v26_l1assign_rq/result/item_sids.json"


@pytest.fixture(autouse=True)
def _real_signal_cache():
    # v28 mutation tests install a synthetic 8-item cache; these tests need the
    # frozen 9,922-item universe.
    V28._SIGNAL_CACHE = None
    yield


def _tokens():
    data = json.loads(V26_SID.read_text())
    keys = sorted(data, key=int)
    return np.asarray([data[k][:3] for k in keys], dtype=np.int64)


def _trigram_counter(tokens):
    return Counter(tuple(int(v) for v in row[:3]) for row in tokens)


def test_v29_preserves_v26_collision_and_trigram_cap():
    tokens = _tokens()
    out, identity = V29.calibrate_tokens(tokens)
    assert identity["proposed"] == 264
    assert identity["accepted"] + identity["rejected_budget"] + identity["rejected_cap"] == 264
    assert identity["accepted"] > 0
    assert identity["final_collision"] <= V29.COLLISION_BUDGET + 1e-12
    assert identity["final_max_trigram"] <= identity["baseline_max_trigram"]
    assert np.array_equal(out[:, :2], tokens[:, :2])
    assert np.array_equal(out[:, 2] != tokens[:, 2], out[:, 2] != tokens[:, 2])


def test_g0_is_bitwise_and_l1_l2_unchanged():
    tokens = _tokens()
    out, identity = V29.calibrate_tokens(tokens, 0.0)
    assert np.array_equal(out, tokens)
    assert identity["accepted"] == identity["proposed"] == 0
    out, identity = V29.calibrate_tokens(tokens)
    assert np.array_equal(out[:, :2], tokens[:, :2])
    assert identity["accepted"] < 264


def test_mutation_zero_budget_rejects_every_switch():
    tokens = _tokens()
    _, identity = V29.calibrate_tokens(tokens, collision_budget=0.0)
    assert identity["accepted"] == 0
    assert identity["rejected_budget"] == identity["proposed"] == 264


def test_mutation_unconstrained_accepts_all_264():
    tokens = _tokens()
    _, identity = V29.calibrate_tokens(tokens, collision_budget=1.0, enforce_cap=False)
    assert identity["accepted"] == 264
    assert identity["rejected_budget"] == identity["rejected_cap"] == 0


def test_mutation_cap_rejects_a_new_overfull_trigram(monkeypatch):
    tokens = np.asarray([[0, 0, 0], [0, 0, 1], [0, 0, 1]], dtype=np.int64)
    # Force a proposal from the unique code 0 into the already-twice code 1.
    monkeypatch.setattr(V29, "propose_switches", lambda arr, strength: [{
        "index": 0, "old": 0, "new": 1, "improvement": 1.0,
        "old_trigram": (0, 0, 0), "new_trigram": (0, 0, 1),
    }])
    _, identity = V29.calibrate_tokens(tokens, collision_budget=1.0)
    assert identity["accepted"] == 0
    assert identity["rejected_cap"] == 1


def test_mutation_target_size_mismatch_fails_closed():
    with pytest.raises(ValueError):
        V29.calibrate_tokens(np.zeros((3, 3), dtype=np.int64))


def test_deterministic_and_v28_switch_count_reproducible():
    tokens = _tokens()
    out1, id1 = V29.calibrate_tokens(tokens)
    out2, id2 = V29.calibrate_tokens(tokens)
    assert np.array_equal(out1, out2)
    assert id1["token_fingerprint"] == id2["token_fingerprint"]
    _, v28 = V28.calibrate_tokens(tokens)
    assert v28["switched"] == 264
