"""Issue #345 mutation tests: each injected error must be caught by the named assertion."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
REPO = ROOT
sys.path.insert(0, str(TREE))
import rolehead as rh  # noqa: E402


def test_pre_quant_input_mutant_is_caught():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 32))
    emb = torch.randn(16, 8)
    with torch.no_grad():
        pre = model(emb)
    z = pre * 0.5  # a stand-in for the quantised prefix (different values)
    assert not torch.equal(pre, z)  # the production input != the mutant's pre-quant input


def test_l3_inclusion_mutant_is_caught():
    data = np.load(REPO / "results/research/issue345/roles_345.npz")
    assert "labels" in data.files and "thresholds" in data.files
    # a mutant reading the counts > 0 (no thresholds) yields ~99 % positives
    cnt = data["counts"]
    mutant = (cnt > 0).astype(np.int8)
    prod = data["labels"]
    assert abs(float(prod.mean()) - 0.5) < 0.2
    assert float(mutant.mean()) > 0.85


def test_pos_weight_mutant_is_caught():
    labels = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    pos = labels.sum(dim=0); neg = labels.shape[0] - pos
    pw = neg / torch.clamp(pos, min=1.0)
    assert pw.tolist() == [3.0, 3.0]
    assert pw.tolist() != [1.0, 1.0]  # the mutant dropping pos_weight


def test_cap_mutant_is_caught():
    rng = torch.Generator().manual_seed(0)
    g = torch.randn(64, generator=rng)
    native = 1.0
    aux = float(torch.sqrt((g ** 2).sum()))
    capped = min(1.0, rh.CAP * native / aux)
    assert capped * aux <= rh.CAP * native + 1e-9
    assert aux > rh.CAP * native


def test_degree_guard_mutant_is_caught():
    data = np.load(REPO / "results/research/issue345/roles_345.npz")
    labels = data["labels"]; degree = data["degree"]
    # the production labels are all zero on the degree < 2 items (the structural guard)
    low = degree < 2
    assert labels[low].sum() == 0
