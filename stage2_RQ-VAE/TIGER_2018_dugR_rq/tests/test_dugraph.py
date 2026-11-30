"""Issue #347 deterministic tests of the dual-graph fusion."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
REPO = TREE.parents[1]
sys.path.insert(0, str(TREE))
import dugraph as dg  # noqa: E402


def _tiny(dim=8):
    torch.manual_seed(0)
    emb = torch.randn(9922, dim)
    return dg.DualGraphFusion(emb, REPO, hidden=16)


def test_shapes_and_residual():
    f = _tiny()
    out = f()
    assert out.shape == (9922, 8)
    assert not torch.allclose(out, f.emb)  # the residual projection is nonzero


def test_supernode_message_is_local():
    f = _tiny()
    h = torch.randn(9922, 16)
    msg = f._hyper_message(h, True)
    inc = f.inc_pp.diff()
    members = (inc > 0).nonzero(as_tuple=True)[0]
    non_members = (inc == 0).nonzero(as_tuple=True)[0]
    assert float(msg[non_members].abs().sum()) == 0.0
    assert float(msg[members].abs().sum()) > 0.0
    # the aggregation is order-free: a triangle permutation must not change the message
    f.tri_members = f.tri_members[:, torch.tensor([2, 0, 1])]
    assert torch.allclose(msg, f._hyper_message(h, True), atol=1e-6, rtol=0)


def test_original_graph_direction():
    f = _tiny()
    h = torch.randn(9922, 16)
    adj = f._adj()
    fwd = torch.sparse.mm(adj, h)
    rev = torch.sparse.mm(adj.transpose(0, 1), h)
    assert not torch.allclose(fwd, rev)


def test_supernode_off_identity():
    f = _tiny()
    h = torch.randn(9922, 16)
    zero = f._hyper_message(h, False)
    assert float(zero.abs().sum()) == 0.0
    # the two-branch forward differs when the supernode messages are on
    f.eval()
    with torch.no_grad():
        on = f(True)
        off = f(False)
    assert not torch.allclose(on, off)


def test_branch_gradients():
    f = _tiny()
    out = f()
    out.sum().backward()
    for name, module in (("o1", f.o1), ("o2", f.o2), ("a1", f.a1), ("a2", f.a2)):
        assert any(p.grad is not None and float(p.grad.abs().sum()) > 0
                   for p in module.parameters()), name
    assert float(f.proj.weight.grad.abs().sum()) > 0


def test_chunked_backward_shares_one_graph():
    """The trainer's N chunk backwards reuse one fused table; only the last may free it."""
    f = _tiny()
    fused = f()
    n = 3
    for k in range(n):
        seg = fused[k * 100:(k + 1) * 100]
        seg.pow(2).mean().backward(retain_graph=(k < n - 1))
    for name, module in (("o1", f.o1), ("a1", f.a1)):
        assert any(p.grad is not None and float(p.grad.abs().sum()) > 0
                   for p in module.parameters()), name
