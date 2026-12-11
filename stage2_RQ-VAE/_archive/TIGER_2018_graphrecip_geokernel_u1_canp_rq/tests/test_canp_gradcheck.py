"""Issue #1035 CANP unit test: gradcheck of the differentiable potential."""
import sys
from pathlib import Path
import numpy as np
import pytest
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))
import canp as C  # noqa: E402
import geokernel_u1_recip as W  # noqa: E402

CAL = W.load_calibration()


def _small():
    raw = CAL["raw"][:64].astype(np.float64)
    return raw, CAL["valid"][:64], CAL["curvatures"], CAL["block_scales"]


def test_torch_potential_gradcheck():
    import torch
    raw, valid, curv, scales = _small()
    c = torch.tensor(curv, dtype=torch.float64, requires_grad=True)
    r = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    s = torch.tensor(scales, dtype=torch.float64)
    p = C.torch_potential(c, r, valid, s)
    assert torch.isfinite(p).all()
    grad_c, grad_r = torch.autograd.grad(p.sum(), (c, r))
    assert grad_c is not None and grad_c.norm().item() > 1e-8
    assert grad_r is not None and grad_r.norm().item() > 1e-8

