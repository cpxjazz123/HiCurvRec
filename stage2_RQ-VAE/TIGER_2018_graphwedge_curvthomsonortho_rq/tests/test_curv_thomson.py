import sys
from pathlib import Path
import torch
TREE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TREE))
import curv_thomson as CT

def test_scale_homogeneity_and_finite():
    torch.manual_seed(0); e=torch.randn(32,8)
    base=CT.thomson_codebook_loss(e)
    for s in (0.01,100.0):
        got=CT.thomson_codebook_loss(e*s)
        assert torch.isfinite(got)
        assert abs(float(got/(s*s)-base)) < 1e-5
    x=torch.stack([torch.zeros(8), torch.zeros(8), torch.randn(8), torch.randn(8)]).requires_grad_()
    loss=CT.thomson_codebook_loss(x); loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(x.grad).all()

def test_gradient_isolation():
    e1=torch.randn(16,8,requires_grad=True); e2=torch.randn(16,8,requires_grad=True)
    loss=CT.thomson_codebook_loss(e1)+CT.thomson_codebook_loss(e2); loss.backward()
    assert e1.grad is not None and e1.grad.norm()>0
    assert e2.grad is not None and e2.grad.norm()>0

def test_gate_limits():
    assert CT.unif_gate([0,0,0,0]) == 0.0
    assert CT.unif_gate([-.5,-.4,-.3,-.2]) == 0.0
    assert 0.0 < CT.unif_gate([.5,.6,.6,.6]) <= 1.0
