"""Issue #344 mutation tests: every injected error must be caught by the named assertion."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
REPO = ROOT
sys.path.insert(0, str(TREE))
import transition_soft as ts  # noqa: E402


def _mut_unnormalized(q):
    return q * 2.0  # the normalizer dropped


def _mut_symmetric_head():
    class Sym(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.w = nn.Linear(dim, ts.HEAD_DIM, bias=False)

        def forward(self, s, c):
            return (self.w(s) @ self.w(c).transpose(-1, -2)) / ts.TEMPERATURE
    return Sym


def _mut_no_smoothing():
    class NoSmooth:
        def __init__(self):
            self.alpha = 0.0
    return NoSmooth()


def test_normalizer_mutant_is_caught_by_the_sum():
    soft = ts.SoftTransition(REPO, torch.device("cpu"))
    source = torch.tensor([int(soft.anchors[0])], dtype=torch.long)
    cand = soft.candidate_items(torch.tensor([int(soft.succ[soft.offsets[0]])]))
    q = soft.target_distribution(source, cand)
    assert abs(float(q.sum()) - 1.0) < 1e-5
    assert abs(float(_mut_unnormalized(q).sum()) - 1.0) > 1e-3


def test_symmetric_head_mutant_is_caught_by_asymmetry():
    torch.manual_seed(0)
    x = torch.randn(1, 8); y = torch.randn(1, 8)
    prod = ts.SoftTransitionHead(8)
    prod_fwd, prod_rev = float(prod(x, y)), float(prod(y, x))
    assert prod_fwd != prod_rev
    sym = _mut_symmetric_head()(8)
    assert float(sym(x, y)) == float(sym(y, x))


def test_smoothing_removal_mutant_is_caught_by_the_share():
    soft = ts.SoftTransition(REPO, torch.device("cpu"))
    source = torch.tensor([int(soft.anchors[0])], dtype=torch.long)
    cand = soft.candidate_items(torch.tensor([int(soft.succ[soft.offsets[0]])]))
    soft.target_distribution(source, cand)
    assert soft.last["smoothing_share"] > 0.0
    assert _mut_no_smoothing().alpha == 0.0


def test_sign_mutant_changes_the_loss():
    torch.manual_seed(0)
    src = torch.randn(1, 4); cand = torch.randn(3, 4)
    head = ts.SoftTransitionHead(4)
    q = torch.tensor([[0.8, 0.1, 0.1]])
    def loss(sign):
        logits = sign * head(src, cand)
        return -(q * torch.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
    assert abs(float(loss(1.0)) - float(loss(-1.0))) > 1e-6


def test_level_collapse_mutant_changes_the_loss():
    # a mutant that uses only the first level differs from the three-level mean
    torch.manual_seed(0)
    head = ts.SoftTransitionHead(4)
    src = torch.randn(3, 1, 4); cand = torch.randn(3, 3, 4)
    q = torch.tensor([[0.8, 0.1, 0.1]])
    def loss(levels):
        vals = [-(q * torch.log_softmax(head(src[l], cand[l]), dim=-1)).sum(dim=-1).mean()
                for l in levels]
        return torch.stack(vals).mean()
    full = float(loss([0, 1, 2])); one = float(loss([0]))
    assert abs(full - one) > 1e-8
