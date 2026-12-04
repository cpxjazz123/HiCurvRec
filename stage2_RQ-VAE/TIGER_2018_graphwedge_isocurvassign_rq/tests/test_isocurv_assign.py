import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import isocurv_assign as IA
import importlib
CD = importlib.import_module('curvdiff_m3' if 'graphm3' in str(Path(__file__)) else 'curvdiff')

def test_cost_matches_pairwise_and_zero_curvature():
    torch.manual_seed(0)
    x, e = torch.randn(5, 32), torch.randn(7, 32)
    s = torch.rand(4) * 0.2 + 0.01
    c = torch.tensor([-0.5, 0.0, 0.4, 0.7])
    got = IA.product_geodesic_cost_matrix(x, e, c, s)
    ref = torch.zeros_like(got)
    for i in range(5):
        for j in range(7):
            ref[i, j] = sum(
                CD.block_distance((x[i, k*8:(k+1)*8] / s[k]).unsqueeze(0),
                                     (e[j, k*8:(k+1)*8] / s[k]).unsqueeze(0), c[k],
                                     torch.ones(()))[0] ** 2 for k in range(4))
    assert torch.isfinite(got).all() and (got >= 0).all()
    assert torch.allclose(got, ref, atol=1e-5)
    z = IA.product_geodesic_cost_matrix(x, e, torch.zeros(4), s)
    eu = (((x.reshape(5,4,8)[:,None] - e.reshape(7,4,8)[None]) / s[None,None,:,None]) ** 2).sum((2,3))
    assert torch.allclose(z, eu, atol=1e-6)

def test_scale_equivariance_and_readout_isometry():
    torch.manual_seed(1)
    x, e = torch.randn(4, 32), torch.randn(6, 32)
    s, c = torch.rand(4) * 0.2 + 0.01, torch.tensor([-0.3, 0.0, 0.5, 0.2])
    a = IA.product_geodesic_cost_matrix(x, e, c, s)
    b = IA.product_geodesic_cost_matrix(x * 0.01, e * 0.01, c, s * 0.01)
    assert torch.equal(a.argmin(1), b.argmin(1))
    head = IA.IsoReadout(32, 32)
    u, v = torch.randn(2, 32)
    g = torch.nn.functional.softplus(head.raw_g)
    du = torch.linalg.vector_norm(head(u) - head(v))
    assert abs(float(du / torch.linalg.vector_norm(u - v) - g)) < 1e-5
    assert head.orthogonality_error() < 1e-5
    loss = head(torch.randn(3, 32)).square().mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())

def test_eval_batch_invariance():
    torch.manual_seed(2)
    head = IA.IsoReadout(32, 32).eval()
    x = torch.randn(6, 32)
    with torch.no_grad():
        assert torch.allclose(head(x)[0], head(x[:1])[0], atol=1e-6)
