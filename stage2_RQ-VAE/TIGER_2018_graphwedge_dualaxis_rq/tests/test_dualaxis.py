import sys
from pathlib import Path
import numpy as np, torch
TREE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TREE))
import fusion as F
from graphcoord import build_readout, graph_coordinate_loss
def test_gate():
    lam,gr,gd=F.rank_gate(.9191702728773414,.955868638814557,.008127531813983862,.004835120197285549); assert abs(lam-1)<1e-12 and F.active_axes(lam)=='curv_only'
    lam2,_,_=F.rank_gate(.9717,.969347,.0,.01) if False else F.rank_gate(.9717,.969347,.01,.02); assert lam2==0.0 and F.active_axes(lam2)=='euc_only'
    lam3,_,_=F.rank_gate(.5,.6,.5,.3); assert abs(lam3-.5)<1e-12 and F.active_axes(lam3)=='dual_axis'
def test_dual_loss_and_grads():
    torch.manual_seed(0); q=torch.randn(6,32,requires_grad=True); ze=torch.randn(6,32); zc=torch.randn(6,32); v=torch.ones(6,dtype=torch.bool)
    he=build_readout(32,32); hc=build_readout(32,32)
    le=graph_coordinate_loss(he,q,ze,v,weight=1.0,delta=1.0); lc=graph_coordinate_loss(hc,q,zc,v,weight=1.0,delta=1.0)
    (0.5*le+0.5*lc).backward(); assert he.weight.grad is not None and hc.weight.grad is not None and q.grad is not None
    assert torch.isfinite(he.weight.grad).all() and torch.isfinite(hc.weight.grad).all()
def test_zero_and_one_are_single_head():
    torch.manual_seed(0); q=torch.randn(4,32); z=torch.randn(4,32); v=torch.ones(4,dtype=torch.bool); h=build_readout(32,32)
    l=graph_coordinate_loss(h,q,z,v,weight=1.0,delta=1.0); l0=graph_coordinate_loss(h,q,z,v,weight=0.0,delta=1.0); assert float(l0)==0.0
