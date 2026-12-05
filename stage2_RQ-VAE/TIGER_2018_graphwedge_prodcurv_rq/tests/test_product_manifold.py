import sys
from pathlib import Path
import torch
TREE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TREE))
import product_manifold as P
def test_zero_curvature():
    torch.manual_seed(0); a=torch.randn(5,32); b=torch.randn(7,32)
    d=P.pairwise_distance(a,b,32); e=(a*a).sum(1,keepdim=True)-2*a@b.t()+(b*b).sum(1,keepdim=True).t()
    assert torch.max(torch.abs(d-e))<1e-12
    z=torch.randn(5,32); valid=torch.ones(5,dtype=torch.bool)
    l=P.product_huber_loss(z,z,valid,torch.tensor(0.0),torch.tensor(0.0)); assert float(l)==0.0
def test_inverse_roundtrip():
    torch.manual_seed(1); v=torch.randn(6,32)*0.2
    for cm,cp in ((0.2,0.0),(0.0,0.2),(0.2,0.2)):
        km=torch.tensor(-cm); kp=torch.tensor(cp)
        a=v[:,:16]; b=v[:,16:]
        assert torch.max(torch.abs(P.residual(a,a,km)))<1e-6
        assert torch.max(torch.abs(P.residual(b,b,kp)))<1e-6
        assert torch.max(torch.abs(P.log_zero(P.exp_zero(a,km),km)-a))<1e-5
        assert torch.max(torch.abs(P.log_zero(P.exp_zero(b,kp),kp)-b))<1e-5
def test_distance_symmetry():
    torch.manual_seed(2); a=torch.randn(5,32)*0.2; km=torch.tensor(-0.2); kp=torch.tensor(0.2)
    d1=P.distance_sq(a[:,None,:],a[None,:,:],km,kp); d2=P.distance_sq(a[None,:,:],a[:,None,:],km,kp)
    assert torch.max(torch.abs(d1-d2))<1e-6 and torch.all(d1>=0)
def test_alpha_gradient():
    torch.manual_seed(3); z=torch.randn(8,32,requires_grad=True); t=torch.randn(8,32); v=torch.ones(8,dtype=torch.bool)
    am=torch.tensor(0.05,requires_grad=True); ap=torch.tensor(0.05,requires_grad=True)
    cm,cp=P.curvature_from_alpha(am,ap)
    loss=P.product_huber_loss(z,t,v,-cm,cp); loss.backward()
    assert am.grad is not None and ap.grad is not None and torch.isfinite(am.grad) and torch.isfinite(ap.grad)
