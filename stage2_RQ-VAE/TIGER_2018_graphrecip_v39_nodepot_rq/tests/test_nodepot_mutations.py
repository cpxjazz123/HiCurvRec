"""Issue #1096 mutation sentinels."""
from __future__ import annotations
from pathlib import Path
import sys
import numpy as np
TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import nodepot_edgeweight as NP  # noqa: E402


def test_mutation_gate_on_at_zero(data):
    import copy
    cal = copy.deepcopy(data["cal"]); cal["curvatures"] = np.zeros(4)
    out = NP.build_targets(data["graph"], data["ids"], cal, phase1_path=data["target_path"], g=1.0)
    assert out["gate"] == 0.0 and np.all(out["W"].data == 1.0)


def test_mutation_g0_not_bitwise(data):
    assert np.array_equal(data["g0"]["arrays"]["coords"], data["coords"])
    assert str(data["g0"]["arrays"]["content_digest"]) == data["digest"]


def test_mutation_kernel_nonpositive_or_asymmetric(data):
    w = data["on"]["W"]
    assert np.all(w.data > 0.0) and (w - w.T).nnz == 0


def test_mutation_normalization_missing(data):
    assert abs(float(data["on"]["W"].max()) - 1.0) < 1e-12


def test_mutation_old_components_or_forbidden_sources():
    for name in ("nodepot_edgeweight.py", "train_rqvae.py"):
        src = (TREE / name).read_text().lower()
        for token in ("forman", "degree", "ollivier", "jaccard", "triangle_closure"):
            assert token not in src
        for old in ("install_l3_bias", "l3_target_loss", "twohop", "w2"):
            assert old not in src
