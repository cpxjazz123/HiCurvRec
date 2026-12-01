"""Issue #386 induced role counts and role-head behavior."""
from __future__ import annotations
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch
from scipy import sparse
TREE=Path(__file__).resolve().parents[1]; REPO=TREE.parents[1]
sys.path.insert(0,str(TREE)); sys.path.insert(0,str(REPO/"results"/"research"/"issue386"))
import graphcoord as G
from model import RQVAE
import build_role_targets as B

def _cfg():
    return SimpleNamespace(hidden_sizes=(8,16),codebook_num=3,codebook_size=(8,8,8),codebook_dim=8,
                           dropout=0.0,beta=0.25,vq_type="vq",ema_decay=0.99,fix_code_embs=False,
                           sk_epsilon=-1.0,sk_iters=-1)

def _model(seed=0,n=6):
    torch.manual_seed(seed); model=RQVAE(_cfg(),in_dim=8); x=torch.randn(n,8)
    _,_,_,_,q=model(x,return_quantized=True); return model,q

def _graph(edges,n):
    rows,cols=[],[]; data=[]
    for a,b in edges: rows += [a,b]; cols += [b,a]; data += [1.0,1.0]
    return sparse.csr_matrix((data,(rows,cols)),shape=(n,n))

def test_induced_roles_path_star_triangle():
    path=B.induced_counts(_graph([(0,1),(1,2),(2,3)],4))[0]
    assert np.allclose(path[0],[0,1,0,0,0])
    assert np.allclose(path[1],[0,0,1,0,0])
    assert np.allclose(path[2],[0,0,1,0,0])
    assert np.allclose(path[3],[0,1,0,0,0])
    star=B.induced_counts(_graph([(0,1),(0,2),(0,3)],4))[0]
    assert np.allclose(star[0],[0,0,0,1,0])
    assert np.allclose(star[1],[0,0,0,0,1])
    tri=B.induced_counts(_graph([(0,1),(1,2),(0,2)],3))[0]
    assert tri[0,0]==1 and tri[0,3]==0 and tri[0,4]==0
    k4=B.induced_counts(_graph([(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)],4))[0]
    assert np.allclose(k4[0],[3,0,0,0,0])
    leaf=B.induced_counts(_graph([(0,1),(1,2),(0,2),(1,3)],4))[0]
    assert leaf[0,0]==1 and leaf[3,0]==0 and np.all(leaf[3,[1,2,3,4]]==0)
    assert np.all(leaf[0,[1,2,3,4]]==0)

def test_role_target_recomputes():
    target=G.RoleTarget(REPO/"results"/"research"/"issue386"/"role_targets.npz")
    assert target.coords.shape==(9922,5) and target.coverage==0.9990929248135456

def test_swapping_role_target_only_changes_that_loss():
    _,q=_model(seed=2); hf=G.build_readout(8,4); hr=G.build_readout(8,2)
    tf=torch.randn(6,4); tr=torch.randn(6,2); valid=torch.tensor([True,True,True,False,True,False])
    fb=G.graph_coordinate_loss(hf,q,tf,valid); rb=G.graph_coordinate_loss(hr,q,tr,valid)
    tr2=tr.clone(); tr2[0]+=1.0
    fa=G.graph_coordinate_loss(hf,q,tf,valid); ra=G.graph_coordinate_loss(hr,q,tr2,valid)
    assert torch.equal(fb,fa) and not torch.equal(rb,ra)

def test_both_heads_and_encoder_gradients():
    _,q=_model(seed=3); hf=G.build_readout(8,4); hr=G.build_readout(8,2); valid=torch.ones(6,dtype=torch.bool)
    loss=G.graph_coordinate_loss(hf,q,torch.randn(6,4),valid)+G.graph_coordinate_loss(hr,q,torch.randn(6,2),valid)
    loss.backward()
    for h in (hf,hr):
        assert h.weight.grad is not None and torch.isfinite(h.weight.grad).all()
        assert float(h.weight.grad.abs().sum())>0

def test_zero_weight_zero():
    _,q=_model(seed=4); h=G.build_readout(8,2)
    z=G.graph_coordinate_loss(h,q,torch.randn(6,2),torch.ones(6,dtype=torch.bool),weight=0.0)
    assert float(z.detach())==0.0


def test_induced_roles_are_permutation_equivariant():
    edges=[(0,1),(1,2),(2,3),(3,0)]
    perm=[2,0,3,1]
    relabeled=[(perm[a],perm[b]) for a,b in edges]
    base=B.induced_counts(_graph(edges,4))[0]
    moved=B.induced_counts(_graph(relabeled,4))[0]
    for old,new in enumerate(perm):
        assert np.allclose(moved[new],base[old])
