"""Issue #1058: zero curvature must reproduce the frozen Phase 1 target bitwise."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
ROOT = TREE.parents[1]

import graphrecip as GM3  # noqa: E402
import graphcoord as GC  # noqa: E402
import v24_edgeweight as EW  # noqa: E402


def test_zero_curvature_target_is_bitwise_phase1(tmp_path):
    frozen = ROOT / "results" / "research" / "issue956" / "graphrecip_k64_base_coords.npz"
    with np.load(frozen, allow_pickle=False) as data:
        reference = {key: np.array(data[key], copy=True) for key in data.files}
    target, identity = EW.build_v24_target(
        frozen_path=frozen, graph=None, base_build=lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("zero branch built a target")),
        target_cls=GM3.RecipTarget, zero_target_cls=GC.GraphTarget,
        on_target_path=tmp_path / "unused.npz",
        seed=42, rank=32, curvatures=np.zeros(len(reference["valid"])), gain=1.0)
    assert identity["branch"] == "OFF"
    assert target.digest == str(reference["content_digest"].item())
    assert np.array_equal(target.raw, reference["raw"].astype(np.float64))
    assert np.array_equal(target.coords, reference["coords"].astype(np.float64))
