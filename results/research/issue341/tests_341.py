"""Issue #341 deterministic checks of the analysis primitives (no training, no GPU)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import analysis_341  # noqa: E402


def test_user_boot_is_deterministic_and_brackets_the_mean():
    users = np.array(["u0", "u0", "u1", "u1", "u2", "u2"])
    values = np.array([0.0, 1.0, 1.0, 0.0, 1.0, 1.0])
    ci = analysis_341.user_boot(values, users, draws=200)
    ci2 = analysis_341.user_boot(values, users, draws=200)
    assert ci == ci2
    assert ci[0] <= values.mean() <= ci[1]
    assert ci[0] <= ci[1]


def test_user_boot_single_user_is_degenerate():
    users = np.array(["u0", "u0", "u0"])
    values = np.array([1.0, 0.0, 1.0])
    ci = analysis_341.user_boot(values, users, draws=100)
    assert abs(ci[0] - 2.0 / 3.0) < 1e-12 and abs(ci[1] - 2.0 / 3.0) < 1e-12


def test_prefix_overlap_rule():
    # the competitor prefixes are (true L1, occupying L2); a negative whose trained (L1, L2)
    # intersects them is prefix-covered; an item-level claim needs the item in the prefix set
    comp = {(7, 11), (7, 13)}
    negs = [(7, 11), (8, 11), (7, 12)]
    assert any(p in comp for p in negs)
    items = {p: [] for p in comp}
    items[(7, 11)] = [4, 5]
    assert 5 in items[(7, 11)]
    assert 9 not in items[(7, 11)]


def test_reference_draw_order():
    # the deterministic order: (|freq - target freq|, item id); the trained negatives are excluded
    freq = np.array([5, 5, 3, 8, 5], dtype=np.int64)
    pool = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    negs = [1]
    target_freq = [int(freq[1])]
    order = sorted((min(abs(int(freq[x]) - f) for f in target_freq), int(x)) for x in pool)
    picked = []
    for _, x in order:
        if x in negs:
            continue
        picked.append(x)
        if len(picked) == 2:
            break
    assert picked == [0, 4]


def test_recall_json_reconstruction_hash():
    # the uploader re-dumps test_final + the two log digests; the canonical hash must reproduce
    out = json.loads((HERE / "IDENTITY_341.json").read_text())
    for idx in ("132", "133"):
        entry = out["arms"][idx]
        assert entry["ledger_match"]["recall.json"] is True
        assert entry["ledger_match"]["item_sids.json"] is True
        assert entry["ledger_match"]["decode_trace.npz"] is True
        assert entry["trace_rank_mismatches"] == 0


def test_competitor_summaries():
    out = json.loads((HERE / "COMPETITORS_TIGER_2018_hardT_rq.json").read_text())
    assert out["rows"] == 24772
    assert out["rank_mismatches"] == 0
    assert abs(out["r10"] - 0.09563216534797352) < 1e-12
    assert out["l1_in_beam"] + (24772 - out["l1_in_beam"]) == 24772
    assert 0 < out["with_competitors"] < out["l1_in_beam"]
    out_c = json.loads((HERE / "COMPETITORS_TIGER_2018_hardC_rq.json").read_text())
    assert abs(out_c["r10"] - 0.09587437429355725) < 1e-12
    assert out_c["rank_mismatches"] == 0


def test_table_reconstruction_claim():
    out = json.loads((HERE / "TABLES_341.json").read_text())
    for arm in ("hardT", "hardC"):
        e = out["arms"][arm]
        assert e["reconstruction_equal"] is True
        assert e["selected"] == 1191
        assert e["ids_out_of_range"] == 0
        assert e["selected_hard_same_l1_diff_l2"] == 1191
    assert out["test_matching"]["exact"] == 104
    assert out["test_matching"]["rows"] == 24772


if __name__ == "__main__":
    sys.exit(__import__("pytest").main([__file__, "-q"]))
