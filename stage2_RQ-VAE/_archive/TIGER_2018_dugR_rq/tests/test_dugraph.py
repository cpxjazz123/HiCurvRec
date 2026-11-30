"""Issue #347 deterministic tests of the dual-graph fusion (inside the model now)."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE / "model"))
import dugraph as dg  # noqa: E402

N = 9922


def _tiny(dim=8):
    torch.manual_seed(0)
    return dg.DualGraphFusion(dim, hidden=16), torch.randn(N, dim)


def test_shapes_and_residual():
    f, table = _tiny()
    out = f(table)
    assert out.shape == (N, 8)
    assert not torch.allclose(out, table)


def test_supernode_message_is_local():
    f, table = _tiny()
    h = torch.randn(N, 16)
    msg = f._hyper_message(h, True)
    inc = f.inc_pp.diff()
    members = (inc > 0).nonzero(as_tuple=True)[0]
    non_members = (inc == 0).nonzero(as_tuple=True)[0]
    assert float(msg[non_members].abs().sum()) == 0.0
    assert float(msg[members].abs().sum()) > 0.0
    f.tri_members = f.tri_members[:, torch.tensor([2, 0, 1])]
    assert torch.allclose(msg, f._hyper_message(h, True), atol=1e-6, rtol=0)


def test_original_graph_direction():
    f, table = _tiny()
    h = torch.randn(N, 16)
    adj = f._adj()
    assert not torch.allclose(torch.sparse.mm(adj, h),
                              torch.sparse.mm(adj.transpose(0, 1), h))


def test_supernode_off_identity():
    f, table = _tiny()
    on = f(table, True)
    off = f(table, False)
    assert not torch.allclose(on, off)


def test_branch_gradients():
    f, table = _tiny()
    f(table).sum().backward()
    for name, module in (("o1", f.o1), ("o2", f.o2), ("a1", f.a1), ("a2", f.a2)):
        assert any(p.grad is not None and float(p.grad.abs().sum()) > 0
                   for p in module.parameters()), name
    assert float(f.proj.weight.grad.abs().sum()) > 0


def test_chunked_backward_shares_one_graph():
    f, table = _tiny()
    fused = f(table)
    n = 3
    for k in range(n):
        seg = fused[k * 100:(k + 1) * 100]
        seg.pow(2).mean().backward(retain_graph=(k < n - 1))
    for name, module in (("o1", f.o1), ("a1", f.a1)):
        assert any(p.grad is not None and float(p.grad.abs().sum()) > 0
                   for p in module.parameters()), name


def test_checkpoint_reproduces_the_fused_table():
    """The export rebinds the SID from the saved weights: a fresh module must agree."""
    f, table = _tiny()
    fused = f(table)
    f2, _ = _tiny()
    f2.load_state_dict(copy.deepcopy(f.state_dict()))
    assert torch.allclose(fused, f2(table), atol=0.0, rtol=0.0)


def test_fuse_accepts_a_cpu_table_on_a_cuda_model():
    import pytest
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    f, table = _tiny()
    f = f.cuda()
    out = f(table)  # the trainer hands over the CPU stage-1 table
    assert out.device.type == "cuda"
    assert torch.allclose(out, f(table.cuda()), atol=1e-5, rtol=1e-4)
