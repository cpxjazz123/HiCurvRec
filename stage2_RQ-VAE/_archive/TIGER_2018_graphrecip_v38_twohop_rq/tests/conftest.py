"""Shared v38 two-hop fixture: one ON build per test session."""
from __future__ import annotations
from pathlib import Path
import sys
import numpy as np
import pytest
TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))
import geokernel_v36_recip as GK  # noqa: E402
import graphrecip as GM3  # noqa: E402
import twohop_diffusion as TH  # noqa: E402

@pytest.fixture(scope="session")
def data():
    cal = TH.load_calibration()
    graph = GM3.load_forward(ROOT.joinpath(*GM3.FORWARD_REL))
    target_path = ROOT.joinpath(*GK.TARGET_REL)
    with np.load(target_path, allow_pickle=False) as d:
        coords = np.asarray(d["coords"], dtype=np.float32)
        valid = np.asarray(d["valid"], dtype=bool)
        ids = np.asarray(d["item_ids"], dtype=np.int64)
        digest = str(d["content_digest"].item())
    g0 = TH.build_target(graph, ids, calibration=cal, gain=0.0)
    on = TH.build_target(graph, ids, calibration=cal, gain=0.1)
    return {"cal": cal, "graph": graph, "coords": coords, "valid": valid,
            "ids": ids, "digest": digest, "target_path": target_path, "g0": g0, "on": on}
