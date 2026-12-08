import sys
from pathlib import Path
import torch
TREE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TREE))
import kappa_space as K
def test_zero_curvature_exact():
    torch.manual_seed(0); v=torch.randn(8,32); z=torch.randn(8,32); k=torch.tensor(0.0)
    assert torch.max(torch.abs(K.exp_zero(v,k)-v))<1e-12
    assert torch.max(torch.abs(K.log_zero(v,k)-v))<1e-12
    assert torch.max(torch.abs(K.residual(v,z,k)-(v-z)))<1e-12
def test_branches_finite():
    torch.manual_seed(0); v=torch.randn(8,32)
    for k in (-0.4,0.4):
        e=K.exp_zero(v,torch.tensor(k)); l=K.log_zero(e,torch.tensor(k))
        assert torch.isfinite(e).all() and torch.isfinite(l).all()
def test_theta_gradient():
    torch.manual_seed(0); q=torch.randn(8,32,requires_grad=True); z=torch.randn(8,32); v=torch.ones(8,dtype=torch.bool)
    theta=torch.zeros((),requires_grad=True)
    loss=K.kappa_huber_loss(q,z,v,K.kappa_from_theta(theta))
    loss.backward(); assert theta.grad is not None and torch.isfinite(theta.grad) and float(theta.grad.abs())>0

def test_inverse_zero_residual():
    import torch
    torch.manual_seed(1); z=torch.randn(6,32)*0.3
    for k in (-0.4,-0.05,0.0,0.05,0.4):
        r=K.residual(z,z,torch.tensor(k)); assert torch.max(torch.abs(r))<1e-6
def test_exp_log_roundtrip():
    import torch
    torch.manual_seed(2); v=torch.randn(6,32)*0.2
    for k in (-0.4,0.0,0.4):
        kk=torch.tensor(k); back=K.log_zero(K.exp_zero(v,kk),kk); assert torch.max(torch.abs(back-v))<1e-5
