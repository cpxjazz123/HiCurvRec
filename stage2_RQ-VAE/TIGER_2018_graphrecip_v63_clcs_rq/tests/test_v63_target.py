"""v63 CLCS target: T_kappa/T63 movement, zero flow and full suffix lock."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

import v63_export as E  # noqa: E402
import v63_operator as OP  # noqa: E402
import v63_target as T  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (ROOT / "assets/behavior_graph_2018/forward.npz").is_file()
    or not T.PHASE1_TARGET.is_file()
    or not T.PHASE1_SID.is_file(),
    reason="host v63 graph/Phase-1 assets are not available",
)


def test_target_digest_matches_identity():
    target = T.V63Target()
    identity = T.load_identity()
    assert target.digest == identity["target_digest"]
    assert target.tk_sha == identity["T_kappa_sha256"]
    assert target.digest != target.tk_sha


def test_target_movement_and_permutation():
    arrays, identity = T.build_target()
    assert identity["moved_rows"] == 72
    assert abs(identity["relative_norm"] - 0.06066315648260001) <= 1e-12
    assert identity["T_kappa_moved_rows"] == 1580
    assert identity["lambda_max_upper"] == 2.0
    assert identity["cells"] == 1575
    assert np.all(arrays["coords"][~arrays["valid"].astype(bool)] == 0.0)


def test_zero_flow_eta_zero_and_constant_kappa_is_bitwise():
    t0, valid, _, sid = T.load_phase1()
    graph = T.load_forward()
    fr = OP.forman_orth(graph)
    for kappa in (np.zeros(fr["u"].size), np.full(fr["u"].size, 0.7)):
        # explicit eta=0 path
        arrays_eta, identity_eta = T.build_target(eta=0.0)
        assert identity_eta["zero_flow"] and np.array_equal(arrays_eta["coords"], arrays_eta["T0"])
        target_eta = SimpleNamespace(coords=arrays_eta["coords"], T0=arrays_eta["T0"],
                                     T_kappa=arrays_eta["T_kappa"],
                                     phase_tokens=arrays_eta["phase_tokens"],
                                     valid=arrays_eta["valid"].astype(bool))
        assert np.array_equal(E.build_item_sids(sid, target_eta), sid)
        arrays, identity = T.build_target(kappa_override=kappa)
        target = SimpleNamespace(coords=arrays["coords"], T0=arrays["T0"],
                                 T_kappa=arrays["T_kappa"],
                                 phase_tokens=arrays["phase_tokens"],
                                 valid=arrays["valid"].astype(bool))
        assert identity["zero_flow"]
        assert np.array_equal(arrays["coords"], arrays["T0"])
        locked = E.build_item_sids(sid, target)
        assert np.array_equal(locked, sid)


def test_cell_locked_sid_is_phase1_per_cell_and_globally_unique():
    arrays, _ = T.build_target()
    target = SimpleNamespace(coords=arrays["coords"], T0=arrays["T0"],
                             T_kappa=arrays["T_kappa"],
                             phase_tokens=arrays["phase_tokens"],
                             valid=arrays["valid"].astype(bool))
    _, _, _, sid = T.load_phase1()
    locked = E.build_item_sids(sid, target)
    assert np.array_equal(locked[:, :2], sid[:, :2])
    assert len(np.unique(locked, axis=0)) == len(locked)
    # Whole suffix multiset is preserved in every (L1,L2) cell.
    for cell in np.unique(sid[:, :2], axis=0):
        idx = np.flatnonzero(np.all(sid[:, :2] == cell, axis=1))
        assert sorted(map(tuple, locked[idx, 2:].tolist())) == sorted(map(tuple, sid[idx, 2:].tolist()))
