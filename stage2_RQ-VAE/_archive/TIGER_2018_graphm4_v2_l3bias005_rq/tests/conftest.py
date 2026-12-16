"""Shared m4 v1 fixture: one ON target build per test session."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))

import geokernel_v2_m4 as GK  # noqa: E402
import v2_l3bias as V1  # noqa: E402


@pytest.fixture(scope="session")
def m4_data():
    calibration = GK.load_calibration()
    graph = GK.load_graph()
    target_path = ROOT.joinpath(*GK.FROZEN_TARGET_REL)
    with np.load(target_path, allow_pickle=False) as data:
        coords = np.asarray(data["coords"], dtype=np.float32)
        valid = np.asarray(data["valid"], dtype=bool)
        item_ids = np.asarray(data["item_ids"], dtype=np.int64)
        digest = str(data["content_digest"].item())
    g0 = V1.build_targets(
        coords, valid, graph, item_ids, calibration,
        phase1_path=target_path, gain=0.0,
    )
    on = V1.build_targets(
        coords, valid, graph, item_ids, calibration,
        phase1_path=target_path, gain=0.1,
    )
    return {
        "cal": calibration, "graph": graph, "coords": coords, "valid": valid,
        "ids": item_ids, "digest": digest, "g0": g0, "on": on,
    }
