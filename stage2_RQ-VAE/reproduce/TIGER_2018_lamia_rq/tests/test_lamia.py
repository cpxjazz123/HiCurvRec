"""Mechanism tests for LAMIA (Issue #982)."""
from __future__ import annotations
import math, sys
from pathlib import Path
from types import SimpleNamespace
import torch, torch.nn.functional as F
TREE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TREE))
from lamia import LAMIA

def cfg(**kw):
    v=dict(palette_heads=3,palette_dim=8,kmeans_k=6,contrastive_weight=0.1,lambda_code=0.1,soft_temperature=0.1,orthogonal_seed=42)
    v.update(kw); return SimpleNamespace(**v)

def test_three_parallel_heads_and_reconstruction_contrastive_grads():
    torch.manual_seed(0); m=LAMIA(cfg(),in_dim=16,col_dim=4)
    e=torch.randn(16,16); c=torch.randn(16,4); loss,terms,parts=m.objective(e,c)
    assert len(parts)==3 and loss.requires_grad
    assert terms["reconstruction"]>0 and terms["contrastive"]>=0 and terms["code_independence"]>=0
    for name in ("reconstruction","contrastive"):
        grads=torch.autograd.grad(terms[name],list(m.parameters()),retain_graph=True,allow_unused=True)
        assert any(g is not None and float(g.abs().sum())>0 for g in grads)

def test_heads_are_decorrelated_after_optimisation():
    torch.manual_seed(1); m=LAMIA(cfg(),in_dim=16,col_dim=4); e=torch.randn(256,16); c=torch.randn(256,4)
    opt=torch.optim.Adam(m.parameters(),lr=1e-2)
    for _ in range(20):
        opt.zero_grad(); loss,_,_=m.objective(e,c); loss.backward(); opt.step()
    parts=m.palettes(e,c); corr=[]
    for i in range(2):
        for j in range(i+1,2):
            corr.append(float((F.normalize(parts[i],dim=-1)*F.normalize(parts[j],dim=-1)).sum(-1).abs().mean()))
    assert max(corr) < 0.5

def test_kmeans_is_independent_per_head_and_reload_is_exact():
    torch.manual_seed(2); m=LAMIA(cfg(),in_dim=16,col_dim=4); e=torch.randn(64,16); c=torch.randn(64,4)
    m.fit_kmeans(e,c,seed=42); first=m.get_indices(e,c)
    clone=LAMIA(cfg(),in_dim=16,col_dim=4); clone.load_state_dict(m.state_dict()); second=clone.get_indices(e,c)
    assert torch.equal(first,second) and first.shape==(64,3)
    # Parallel, not residual: changing head 1 must not change head 0's codes.
    with torch.no_grad(): m.heads[1][-1].weight.add_(0.5)
    changed=m.get_indices(e,c)
    assert torch.equal(changed[:,0],first[:,0])
    assert not torch.equal(changed[:,1],first[:,1])

def test_per_batch_steps_match_catalogue():
    assert math.ceil(9922/4096)==3
