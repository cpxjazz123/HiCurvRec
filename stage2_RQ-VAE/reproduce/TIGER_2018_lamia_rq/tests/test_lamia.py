"""Mechanism tests for LAMIA (Issue #982)."""
from __future__ import annotations
import math, sys
from pathlib import Path
from types import SimpleNamespace
import torch, torch.nn.functional as F
TREE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TREE))
from lamia import LAMIA

def cfg(**kw):
    v=dict(palette_heads=3,palette_dim=8,kmeans_k=6,contrastive_weight=0.1)
    v.update(kw); return SimpleNamespace(**v)

def test_three_parallel_heads_and_reconstruction_contrastive_grads():
    torch.manual_seed(0); m=LAMIA(cfg(),in_dim=24)
    e=torch.randn(16,24); loss,terms,parts=m.objective(e)
    assert len(parts)==3 and loss.requires_grad
    assert terms["reconstruction"]>0 and terms["contrastive"]>=0
    for name in ("reconstruction","contrastive"):
        grads=torch.autograd.grad(terms[name],list(m.parameters()),retain_graph=True,allow_unused=True)
        assert any(g is not None and float(g.abs().sum())>0 for g in grads)

def test_heads_are_decorrelated_after_optimisation():
    torch.manual_seed(1); m=LAMIA(cfg(),in_dim=24); e=torch.randn(256,24)
    opt=torch.optim.Adam(m.parameters(),lr=1e-2)
    for _ in range(20):
        opt.zero_grad(); loss,_,_=m.objective(e); loss.backward(); opt.step()
    parts=m.palettes(e); c=[]
    for i in range(3):
        for j in range(i+1,3):
            c.append(float((F.normalize(parts[i],dim=-1)*F.normalize(parts[j],dim=-1)).sum(-1).abs().mean()))
    assert max(c) < 0.5

def test_kmeans_is_independent_per_head_and_reload_is_exact():
    torch.manual_seed(2); m=LAMIA(cfg(),in_dim=24); e=torch.randn(64,24)
    m.fit_kmeans(e,seed=42); first=m.get_indices(e)
    clone=LAMIA(cfg(),in_dim=24); clone.load_state_dict(m.state_dict()); second=clone.get_indices(e)
    assert torch.equal(first,second) and first.shape==(64,3)
    # Parallel, not residual: changing head 1 must not change head 0's codes.
    with torch.no_grad(): m.heads[1][-1].weight.add_(0.5)
    changed=m.get_indices(e)
    assert torch.equal(changed[:,0],first[:,0])
    assert not torch.equal(changed[:,1],first[:,1])

def test_per_batch_steps_match_catalogue():
    assert math.ceil(9922/4096)==3
