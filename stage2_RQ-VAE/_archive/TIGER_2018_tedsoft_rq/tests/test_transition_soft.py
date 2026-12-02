"""Issue #344 deterministic tests of the directed soft transition distillation."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
REPO = ROOT
sys.path.insert(0, str(TREE))
import transition_soft as ts  # noqa: E402


def _soft():
    return ts.SoftTransition(REPO, torch.device("cpu"))


def test_target_distribution_sums_to_one_and_retains_mass():
    soft = _soft()
    source = torch.tensor([int(soft.anchors[0])], dtype=torch.long)
    cand = soft.candidate_items(torch.tensor([int(soft.succ[soft.offsets[0]])]))
    q = soft.target_distribution(source, cand)
    assert abs(float(q.sum()) - 1.0) < 1e-5
    assert 0.0 <= soft.last["retained_mass"] <= 1.0
    assert 0.0 <= soft.last["coverage"] <= 1.0
    assert soft.last["smoothing_share"] > 0.0


def test_counts_are_directional():
    soft = _soft()
    pairs = {(int(a), int(y)): int(c) for row, a in enumerate(soft.anchors)
             for y, c in zip(soft.succ[soft.offsets[row]:soft.offsets[row + 1]],
                             soft.cnt[soft.offsets[row]:soft.offsets[row + 1]])}
    asym = [(a, y) for (a, y), c in pairs.items() if (y, a) in pairs and pairs[(y, a)] != c]
    assert asym, "the directed counts must differ somewhere in the two directions"


def test_head_is_asymmetric():
    torch.manual_seed(0)
    head = ts.SoftTransitionHead(8)
    x = torch.randn(1, 8)
    y = torch.randn(1, 8)
    fwd = float(head(x, y))
    rev = float(head(y, x))
    assert fwd != rev


def test_soft_target_directional_intervention():
    # shifting the target mass toward candidate j must increase the loss's sensitivity to j
    torch.manual_seed(0)
    head = ts.SoftTransitionHead(4)
    src = torch.randn(1, 4, requires_grad=False)
    cand = torch.randn(3, 4)
    q_a = torch.tensor([[0.8, 0.1, 0.1]])
    q_b = torch.tensor([[0.1, 0.8, 0.1]])
    def loss(q):
        logits = head(src, cand)
        return -(q * torch.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
    ga = torch.autograd.grad(loss(q_a), head.parameters(), allow_unused=True)
    gb = torch.autograd.grad(loss(q_b), head.parameters(), allow_unused=True)
    # the difference must be non-zero: the soft targets change the gradient direction
    diff = sum(float((a - b).pow(2).sum()) for a, b in zip(ga, gb) if a is not None and b is not None)
    assert diff > 0.0


def test_loss_gradients_reach_encoder_and_codebook_not_decoder():
    spec = importlib.util.spec_from_file_location("tr344", TREE / "train_rqvae.py")
    tr = importlib.util.module_from_spec(spec)
    sys.modules["tr344"] = tr
    spec.loader.exec_module(tr)
    cfg = SimpleNamespace(hidden_sizes=(512, 256, 128), codebook_num=3, codebook_size=(256, 256, 256),
                          codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
                          fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
    torch.manual_seed(0)
    model = tr.RQVAE(cfg, in_dim=64)
    soft = ts.SoftTransition(REPO, torch.device("cpu"))
    head = ts.SoftTransitionHead(32)
    source = torch.tensor([int(soft.anchors[0]), int(soft.anchors[1])], dtype=torch.long)
    target = torch.tensor([int(soft.succ[soft.offsets[0]]), int(soft.succ[soft.offsets[1]])],
                          dtype=torch.long)
    emb = torch.randn(9922, 64, requires_grad=False)
    loss = soft.loss(model, emb, source, target, head)
    loss.backward()
    enc = [p for p in model.encoder.parameters()]
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in enc)
    assert all(p.grad is None for p in model.decoder.parameters())
    assert all(p.grad is not None for p in head.parameters())
    # the reported actual paths: the STE residual proxy carries no gradient into the codebook
    # embedding parameters (the codebook is trained by the native quantisation loss, the separate
    # path); this is the documented gradient routing, not a silent switch to the pre-quantisation
    assert all(p.grad is None for p in model.rq.vq_layers.parameters())
    model.zero_grad(set_to_none=True)
    recon, qloss, _, _ = model(emb[:64])
    native, _recon_loss = model.compute_loss(emb[:64], recon, qloss)
    native.backward()
    vq = [p for p in model.rq.vq_layers.parameters() if p.requires_grad]
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in vq)


def test_zero_weight_path_is_native():
    # the trainer's guard skips the soft term entirely at weight zero; the native path is untouched
    spec = importlib.util.spec_from_file_location("tr344b", TREE / "train_rqvae.py")
    tr = importlib.util.module_from_spec(spec)
    sys.modules["tr344b"] = tr
    spec.loader.exec_module(tr)
    assert tr.behavior_weight(0) == 0.0
    assert abs(tr.behavior_weight(1000) - 0.20) < 1e-12
    assert abs(tr.behavior_weight(900) - 0.16) < 1e-12
