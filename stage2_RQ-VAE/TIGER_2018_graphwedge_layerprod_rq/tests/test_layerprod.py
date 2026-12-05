import sys
from pathlib import Path
import torch
TREE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TREE))
import product_manifold as P
def test_layer_specific_distance():
    torch.manual_seed(0); a=torch.randn(4,32); b=torch.randn(5,32)
    P.set_layer_curvature([(0.0,0.0),(0.05,0.05),(0.02,0.02)])
    d0=P.pairwise_distance(a,b,32,0); d1=P.pairwise_distance(a,b,32,1)
    assert torch.max(torch.abs(d0-d1))>1e-9
def test_zero_layers():
    torch.manual_seed(0); a=torch.randn(4,32); b=torch.randn(5,32)
    P.set_layer_curvature([(0.0,0.0)]*3)
    e=(a*a).sum(1,keepdim=True)-2*a@b.t()+(b*b).sum(1,keepdim=True).t()
    for i in range(3): assert torch.max(torch.abs(P.pairwise_distance(a,b,32,i)-e))<1e-12
