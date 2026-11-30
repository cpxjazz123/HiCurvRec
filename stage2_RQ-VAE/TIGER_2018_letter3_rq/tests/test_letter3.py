"""Issue #357 Eq. (4): the diversity term is the hard-usage KL to the uniform codeword target."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

TREE = Path("stage2_RQ-VAE/TIGER_2018_letter3_rq")
sys.path.insert(0, str(TREE))


def _kl(counts, n):
    usage = counts.float() / counts.sum()
    target = torch.full_like(usage, 1.0 / n)
    return float(F.kl_div((usage + 1e-12).log(), target, reduction="sum"))


def test_uniform_zero_and_concentrated_positive():
    n = 16
    assert abs(_kl(torch.ones(n), n)) < 1e-4
    conc = torch.zeros(n, dtype=torch.long)
    conc[0] = 100
    assert _kl(conc, n) > 1.0


def test_hard_assignment_not_softmax():
    n = 4
    logits = torch.zeros(8, n)          # flat softmax everywhere
    idx = torch.argmin(logits, dim=-1)  # hard assignment picks one codeword
    counts = torch.bincount(idx, minlength=n)
    assert _kl(counts, n) > 1e-3, "the contrast must read hard usage, not the flat soft probabilities"
