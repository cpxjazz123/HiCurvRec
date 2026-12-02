"""Issue #345 deterministic tests: the role labels, the L1+L2-only input, the routing, the cap."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
import torch

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
REPO = ROOT
sys.path.insert(0, str(TREE))
import rolehead as rh  # noqa: E402


def _roles_module():
    spec = importlib.util.spec_from_file_location(
        "build_roles_t", REPO / "results/research/issue345/build_roles_345.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["build_roles_t"] = m
    spec.loader.exec_module(m)
    return m


def test_role_hand_computation_on_a_cycle():
    br = _roles_module()
    # 0 -> 1 -> 2 -> 0: every node is the source and the middle of the (rotated) 3-cycle
    edges = np.array([[0, 1], [1, 2], [2, 0]])
    mat = br.graph_from_pairs(edges)
    counts, deg = br.roles(mat, None)
    assert counts.shape == (9922, 7)
    for i in (0, 1, 2):
        assert counts[i, 0] == 1.0  # tri_out
        assert counts[i, 1] == 1.0  # tri_mid
        # the two-hop over the cycle has no direct closing edge, so the chain roles also fire
        assert counts[i, 2] == 1.0  # chain_head
    assert counts[3, 0] == 0.0


def test_l1l2_only_input():
    spec = importlib.util.spec_from_file_location("tr345", TREE / "train_rqvae.py")
    tr = importlib.util.module_from_spec(spec)
    sys.modules["tr345"] = tr
    spec.loader.exec_module(tr)
    cfg = SimpleNamespace(hidden_sizes=(512, 256, 128), codebook_num=3, codebook_size=(256, 256, 256),
                          codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
                          fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
    torch.manual_seed(0)
    model = tr.RQVAE(cfg, in_dim=64)
    emb = torch.randn(32, 64)
    with torch.no_grad():
        z1 = rh.prefix_quantized(model, emb).clone()
        with torch.no_grad():
            model.rq.vq_layers[2].embed.weight.add_(1.0)  # perturb the L3 codebook only
        z2 = rh.prefix_quantized(model, emb)
        assert torch.equal(z1, z2)  # the L3 codebook cannot influence the head input
        pre = model.encoder(emb)
        assert not torch.equal(pre, z1)  # the input is the quantised prefix, not the pre-quant latent


def test_zero_coefficient_adds_nothing():
    aux = rh.RoleAux(REPO, torch.device("cpu"), coeff=0.0)
    head = rh.RoleHead(32)
    enc = torch.nn.Sequential(torch.nn.Linear(2, 2))
    class Raw(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Sequential(torch.nn.Linear(2, 2))
    raw = Raw()
    for p in list(raw.parameters()) + list(head.parameters()):
        p.grad = torch.zeros_like(p)
    stats = aux.step(raw, torch.randn(9922, 2), head, 1)
    assert stats["scale"] == 0.0
    assert all(float(p.grad.abs().sum()) == 0.0 for p in raw.parameters())


def test_actual_gradient_paths():
    spec = importlib.util.spec_from_file_location("tr345b", TREE / "train_rqvae.py")
    tr = importlib.util.module_from_spec(spec)
    sys.modules["tr345b"] = tr
    spec.loader.exec_module(tr)
    cfg = SimpleNamespace(hidden_sizes=(512, 256, 128), codebook_num=3, codebook_size=(256, 256, 256),
                          codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
                          fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
    torch.manual_seed(0)
    model = tr.RQVAE(cfg, in_dim=64)
    emb = torch.randn(9922, 64)
    aux = rh.RoleAux(REPO, torch.device("cpu"))
    head = rh.RoleHead(32)
    for p in list(model.parameters()) + list(head.parameters()):
        p.grad = None
    idx = torch.from_numpy(aux.next_batch())
    z = rh.prefix_quantized(model, emb[idx])
    loss = torch.nn.functional.binary_cross_entropy_with_logits(head(z), aux.labels[idx],
                                                                pos_weight=aux.pos_weight)
    loss.backward()
    enc = [p for p in model.encoder.parameters()]
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in enc)
    assert all(p.grad is None for p in model.rq.vq_layers.parameters())  # the codebook rule untouched
    assert all(p.grad is not None for p in head.parameters())
    assert all(p.grad is None for p in model.decoder.parameters())


def test_label_thresholds_are_stratified():
    data = np.load(REPO / "results/research/issue345/roles_345.npz")
    thr = data["thresholds"]
    assert thr.shape[0] == 7 and thr.min() >= 1.0
    assert not np.allclose(thr, thr[0])  # the thresholds differ across the strata/roles
    labels = data["labels"]
    assert labels.shape == (9922, 7)
    assert 0.2 < labels.mean() < 0.8
