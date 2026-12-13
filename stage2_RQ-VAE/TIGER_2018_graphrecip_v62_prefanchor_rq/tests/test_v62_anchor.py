"""Issue #1167: anchor hard gate, zero-flow, and four-code export checks."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))

import v62_export as X  # noqa: E402
import v62_l3diff as D  # noqa: E402
import v62_target as T  # noqa: E402

TARGET = T.ROOT.joinpath(*T.TARGET_REL)
HOST = X.PHASE1_SID.is_file()
pytestmark = pytest.mark.skipif(not HOST, reason="Phase-1 SID host asset is absent")


def test_anchor_is_smallest_degree_prefix_and_tie_is_deterministic():
    degree = np.asarray([0.0, 5.0, 3.0, 2.0, 0.0])
    mask, report = D.select_anchor(degree)
    # 80% of 10 = 8; 5 + 3 is the smallest prefix.
    assert mask.tolist() == [False, True, True, False, False]
    assert report["minimal_prefix"] is True
    assert report["anchor_mass_fraction"] >= 0.80
    assert report["anchor_mass_fraction"] < 0.81


def test_zero_flow_is_bitwise_and_anchor_does_not_change_it():
    a = sp.csr_matrix(np.asarray([
        [0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0],
    ], dtype=np.float64))
    t0 = np.random.default_rng(9).normal(size=(4, 4))
    edges = D.forman_orth(a)["u"].size
    for kappa in (np.zeros(edges), np.full(edges, 0.3)):
        result = D.build_target(a, t0, kappa_override=kappa)
        assert result["zero_flow"] is True
        assert np.array_equal(result["T_v62"], t0)
        assert np.array_equal(result["T_kappa"], t0)
        # Anchor selection itself must not create a flow.
        assert np.array_equal(D.apply_anchor(result["T_v62"], t0, result["anchor_mask"]), t0)


def test_real_target_tail_intersects_v61_moved_items_and_anchor_is_bitwise():
    if not TARGET.is_file():
        pytest.skip("built v62 target is absent")
    target = T.V62Target()
    phase = np.load(ROOT / "results/research/issue956/graphrecip_k64_base_coords.npz",
                    allow_pickle=False)
    t0 = np.asarray(phase["coords"], dtype=np.float32)
    coords = target.coords.astype(np.float32)
    assert np.array_equal(coords[target.anchor], t0[target.anchor])
    assert target.anchor_count > 0
    assert target.v61_moved_count == 1580
    assert target.v61_tail_intersection > 0
    assert target.tail_moved_count > 0
    assert target.tail_moved_fraction > 0.0
    assert abs(target.degree_spearman) <= 0.3


def test_export_anchor_rows_keep_full_phase1_and_tail_l12_frozen():
    phase1 = X._phase1_full()
    anchor = np.zeros(len(phase1), dtype=bool)
    anchor[:10] = True
    # Candidate three-token table: anchors unchanged, tail L3 perturbed only.
    raw3 = phase1[:, :3].copy()
    raw3[~anchor, 2] = (raw3[~anchor, 2] + 1) % 256
    full = X.extend_anchor_collisions(raw3, phase1, anchor, [256, 256, 256])
    assert np.array_equal(full[anchor], phase1[anchor])
    assert np.array_equal(full[~anchor, :2], phase1[~anchor, :2])
    assert len(np.unique(full, axis=0)) == len(full)
    audit = X.assert_anchor_freeze(full, phase1, anchor)
    assert audit["anchor_mismatches"] == 0
    assert audit["tail_col1_mismatches"] == 0
    assert audit["tail_col2_mismatches"] == 0


def test_zero_flow_export_is_bitwise_phase1_and_g1_passes():
    phase1 = X._phase1_full()
    anchor = np.zeros(len(phase1), dtype=bool)
    anchor[:100] = True
    full = X.extend_anchor_collisions(phase1[:, :3], phase1, anchor, [256, 256, 256])
    assert np.array_equal(full, phase1)
    out = ROOT / "results/research/issue1167/export_check/item_sids.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({str(i): [int(v) for v in row] for i, row in enumerate(full)}))
    entry = X.run_g1_check(out)
    assert entry["pass"] is True
    assert entry["col1_mismatches"] == 0 and entry["col2_mismatches"] == 0


def test_model_files_are_byte_identical_to_phase1_baseline():
    baseline = ROOT / "stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq/model"
    for path in sorted((TREE / "model").glob("*.py")):
        twin = baseline / path.name
        assert twin.is_file(), path.name
        assert path.read_bytes() == twin.read_bytes(), path.name


def test_real_anchor_export_candidate_is_unique_and_g1_passes():
    phase1 = X._phase1_full()
    target = T.V62Target()
    raw3 = phase1[:, :3].copy()
    # Use the v61 L3 token as the tail candidate; this proves the export path
    # handles real moved tokens without starting a new Stage2 run.
    v61_path = ROOT / "results/stage2_RQ-VAE/_runs/stage2_3a6b5a07bf5543f583b08d8ab3032dce/TIGER_2018_graphrecip_v61_l3diff_rq/result/item_sids.json"
    v61 = np.asarray(list(json.loads(v61_path.read_text()).values()), dtype=np.int64) if v61_path.is_file() else None
    if v61 is None:
        pytest.skip("v61 SID is absent")
    raw3[~target.anchor, 2] = v61[~target.anchor, 2]
    full = X.extend_anchor_collisions(raw3, phase1, target.anchor, [256, 256, 256])
    audit = X.assert_anchor_freeze(full, phase1, target.anchor)
    assert audit["unique"] == len(full)
    out = ROOT / "results/research/issue1167/export_check/real_tail_sids.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({str(i): [int(v) for v in row] for i, row in enumerate(full)}))
    entry = X.run_g1_check(out)
    assert entry["pass"] is True
