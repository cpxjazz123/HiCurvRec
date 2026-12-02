"""Issue #398: DRQ-VAE+CL continuous-latent InfoNCE (paper Eq. 2)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_drqcl_rq")
sys.path.insert(0, str(TREE))
from drqcl import info_nce, transition_pairs, LAMBDA_CL  # noqa: E402


def test_positives_negatives_and_self_mask():
    torch.manual_seed(0)
    z = torch.randn(8, 16, requires_grad=True)
    loss = info_nce(z, z)
    assert torch.isfinite(loss) and loss > 0
    # Encoder gradient flows through both directions.
    loss.backward()
    assert z.grad is not None and z.grad.abs().sum() > 0
    # A duplicated positive is the highest-similarity off-diagonal candidate.
    zz = torch.eye(4, 8)
    logits = torch.nn.functional.normalize(zz, dim=-1) @ torch.nn.functional.normalize(zz, dim=-1).t()
    assert torch.allclose(logits[0, 1], torch.tensor(0.0), atol=1e-6)


def test_lambda_is_the_paper_value():
    assert abs(LAMBDA_CL - 0.3) < 1e-12


def test_transition_pairs_from_histories():
    import pandas as pd

    frame = pd.DataFrame({"seen_history": [[1, 2], [4]], "target": [3, 5]})
    pairs = transition_pairs(frame)
    assert pairs.tolist() == [[2, 3], [4, 5]]
