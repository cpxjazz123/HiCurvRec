"""Issue #1093 mutation sentinels."""
from __future__ import annotations
from pathlib import Path
import sys
import numpy as np
TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import twohop_diffusion as TH  # noqa: E402


def test_mutation_gate_stays_on_at_zero(data):
    import copy
    cal = copy.deepcopy(data["cal"]); cal["curvatures"] = np.zeros(4)
    out = TH.build_target(data["graph"], data["ids"], calibration=cal, gain=0.1)
    assert out["gate"] == 0.0 and out["W2"].nnz == 0


def test_mutation_twohop_active_at_g0(data):
    assert data["g0"]["W2"].nnz == 0 and data["g0"]["W2_added_edges"] == 0


def test_mutation_graph_not_symmetric_or_positive(data):
    w = data["on"]["W"]
    assert (w - w.T).nnz == 0
    assert np.all(w.data > 0.0)
    assert np.all(w.diagonal() == 0.0)


def test_mutation_normalization_missing(data):
    assert abs(float(data["on"]["W"].max()) - 1.0) < 1e-12


def test_mutation_mixed_curvature_source():
    for name in ("twohop_diffusion.py", "train_rqvae.py"):
        src = (TREE / name).read_text().lower()
        for token in ("graphm4", "issue495", "issue553", "graphrecip_k64_base"):
            assert token not in src
