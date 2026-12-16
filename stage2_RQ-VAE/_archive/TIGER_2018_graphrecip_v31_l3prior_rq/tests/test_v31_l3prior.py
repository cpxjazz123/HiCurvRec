"""Issue #1072: Phase-1 trigram-prior L3 calibration."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))
import v31_l3prior as V31  # noqa: E402

V26_SID = ROOT / "results/stage2_RQ-VAE/_runs/stage2_rebind_62574305873c/TIGER_2018_graphrecip_v26_l1assign_rq/result/item_sids.json"


@pytest.fixture(autouse=True)
def _real_cache():
    V31._SIGNAL_CACHE = None
    V31._PRIOR_CACHE = None
    yield


def _tokens():
    data = json.loads(V26_SID.read_text())
    keys = sorted(data, key=int)
    return np.asarray([data[k][:3] for k in keys], dtype=np.int64)


def test_real_proposals_and_budget():
    tokens = _tokens()
    assert len(V31.propose_switches(tokens)) == 264
    out, ident = V31.calibrate_tokens(tokens)
    assert ident["proposed"] == 264
    assert ident["accepted"] == 55
    assert ident["rejected_prior"] == 1
    assert ident["rejected_budget"] == 208
    assert ident["accepted"] + ident["rejected_prior"] + ident["rejected_budget"] == 264
    assert ident["final_collision"] <= V31.COLLISION_BUDGET + 1e-12
    assert np.array_equal(out[:, :2], tokens[:, :2])
    assert ident["prior_before"]["prior_nonzero"] == 7
    assert ident["prior_after"]["prior_nonzero"] == 7


def test_g0_is_bitwise_and_l1_l2_unchanged():
    tokens = _tokens()
    out, ident = V31.calibrate_tokens(tokens, 0.0)
    assert np.array_equal(out, tokens)
    assert ident["accepted"] == ident["proposed"] == 0


def test_prior_rejects_when_new_support_is_lower(monkeypatch):
    tokens = np.asarray([[0, 0, 0], [0, 0, 1]], dtype=np.int64)
    monkeypatch.setattr(V31, "propose_switches", lambda arr, strength: [{
        "index": 0, "old": 0, "new": 1, "improvement": 1.0,
        "old_trigram": (0, 0, 0), "new_trigram": (0, 0, 1),
    }])
    monkeypatch.setattr(V31, "load_prior", lambda: (Counter({(0, 0, 0): 1, (0, 0, 1): 0}), "test"))
    _, ident = V31.calibrate_tokens(tokens, collision_budget=1.0)
    assert ident["accepted"] == 0
    assert ident["rejected_prior"] == 1


def test_prior_accepts_equal_or_higher_support(monkeypatch):
    tokens = np.asarray([[0, 0, 0], [0, 0, 1]], dtype=np.int64)
    monkeypatch.setattr(V31, "propose_switches", lambda arr, strength: [{
        "index": 0, "old": 0, "new": 1, "improvement": 1.0,
        "old_trigram": (0, 0, 0), "new_trigram": (0, 0, 1),
    }])
    monkeypatch.setattr(V31, "load_prior", lambda: (Counter({(0, 0, 0): 0, (0, 0, 1): 1}), "test"))
    out, ident = V31.calibrate_tokens(tokens, collision_budget=1.0)
    assert ident["accepted"] == 1
    assert out[0, 2] == 1


def test_mutation_zero_budget_rejects_every_switch():
    tokens = _tokens()
    _, ident = V31.calibrate_tokens(tokens, collision_budget=0.0)
    assert ident["accepted"] == 0
    assert ident["rejected_budget"] == 263
    assert ident["rejected_prior"] == 1


def test_prior_stats_and_determinism():
    tokens = np.asarray([[0, 0, 0], [0, 0, 0], [0, 0, 1]], dtype=np.int64)
    stats = V31.prior_stats(tokens, Counter({(0, 0, 0): 2, (0, 0, 1): 1}))
    assert stats["prior_max"] == 2 and stats["prior_nonzero"] == 3
    tokens = _tokens()
    out1, id1 = V31.calibrate_tokens(tokens)
    out2, id2 = V31.calibrate_tokens(tokens)
    assert np.array_equal(out1, out2)
    assert id1["token_fingerprint"] == id2["token_fingerprint"]
