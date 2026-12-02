"""Issue #460: k-core shell role target and L2 item×code bias."""
from __future__ import annotations

import subprocess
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
import graphcore as G  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=0.003, sk_iters=50)


def _model(seed=7):
    torch.manual_seed(seed)
    return RQVAE(_cfg(), in_dim=8).eval()


def test_core_known_answers():
    p4 = np.array([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]], dtype=float)
    core = G.core_numbers(p4)
    assert core.tolist() == [1, 1, 1, 1]
    k4 = np.ones((4, 4), dtype=float) - np.eye(4)
    assert G.core_numbers(k4).tolist() == [3, 3, 3, 3]
    k13 = np.array([[0, 1, 1, 1], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]], dtype=float)
    assert G.core_numbers(k13).tolist() == [1, 1, 1, 1]
    assert G.core_numbers(np.zeros((3, 3))).tolist() == [0, 0, 0]


def test_role_definition_and_mask():
    core = np.array([3, 1, 1, 0, 0], dtype=np.int64)
    degree = np.array([9, 4, 1, 2, 0], dtype=np.int64)
    role, mask = G.shell_role(core, degree)
    assert mask.tolist() == [True, True, False, True, False]
    assert role[0] == pytest.approx(1.0)
    assert role[1] == pytest.approx(0.5)
    assert role[2] == 0.0 and role[4] == 0.0


def test_full_graph_stats_and_degree_control():
    graph, ids = G.load_graph()
    core = G.core_numbers(graph)
    degree = graph.sum(axis=1).A1.astype(np.int64)
    role, mask = G.shell_role(core, degree)
    stats = G.role_stats(core, role, mask, degree)
    assert np.array_equal(ids, np.arange(graph.shape[0]))
    assert stats["valid_nodes"] + stats["masked_nodes"] == graph.shape[0]
    assert stats["isolated_nodes"] == int((degree == 0).sum())
    assert stats["core_degree_spearman"] is not None
    assert any(bucket["std"] and bucket["std"] > 0 for bucket in stats["degree_buckets"])
    control = G.rolebar_probe(role, degree.astype(float), mask)
    assert control["max_abs_difference"] > 1e-6


def test_role_bias_is_item_by_code_and_masked_zero():
    pi = torch.tensor([[0.7, 0.3], [0.0, 0.0], [0.4, 0.6]])
    role = torch.tensor([0.2, 0.9, 0.8])
    mask = torch.tensor([True, False, True])
    bias = G.role_bias(pi, role, mask, 0.1)
    assert bias.shape == (3, 2)
    assert torch.isfinite(bias).all()
    assert torch.equal(bias[1], torch.zeros(2))
    zero = G.role_bias(pi, role, mask, 0.0)
    assert torch.equal(zero, torch.zeros(3, 2))
    # mask all false -> all rows zero, and a zero-mass code stays finite.
    empty = G.role_bias(pi, role, torch.zeros(3, dtype=torch.bool), 0.1)
    assert torch.equal(empty, torch.zeros(3, 2))


def test_zero_eta_is_bitwise_baseline_forward_and_export():
    script = r'''
import sys, numpy as np, torch
from types import SimpleNamespace
tree = sys.argv[1]
sys.path.insert(0, tree)
from model import RQVAE
torch.manual_seed(42)
cfg = SimpleNamespace(hidden_sizes=(8,16), codebook_num=3, codebook_size=(8,8,8),
    codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
    fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
model = RQVAE(cfg, in_dim=8).eval()
x = torch.randn(32,8)
model.init_codebook(x)
with torch.no_grad():
    tokens = model.get_indices(x).cpu().numpy()
np.savez(sys.argv[2], tokens=tokens)
'''
    base = REPO / "stage2_RQ-VAE" / "baseline" / "TIGER_2018_graphcoord_rq"
    outs = {}
    for name, tree in (("baseline", base), ("candidate", TREE)):
        path = Path(__file__).resolve().parent / (name + "_core_zero.npz")
        subprocess.run([sys.executable, "-c", script, str(tree), str(path)], check=True,
                       cwd=str(REPO))
        outs[name] = path
    try:
        with np.load(outs["baseline"]) as a, np.load(outs["candidate"]) as b:
            assert np.array_equal(a["tokens"], b["tokens"])
    finally:
        for path in outs.values():
            path.unlink(missing_ok=True)


def test_nonzero_bias_changes_l2_and_keeps_l1_l3_on_batch():
    model = _model(seed=5)
    x = torch.randn(32, 8)
    ids = torch.arange(32)
    with torch.no_grad():
        before = model.get_indices(x)
    role = torch.linspace(0.0, 2.0, 32)
    mask = torch.ones(32, dtype=torch.bool)
    model.set_role_prior(role, mask, 0.85)
    with torch.no_grad():
        after = model.get_indices(x, item_ids=ids)
    assert torch.equal(before[:, 0], after[:, 0])
    assert int((before[:, 1] != after[:, 1]).sum()) > 0
    assert torch.equal(before[:, 2], after[:, 2])
    # Finite encoder and L2 codebook gradients on the biased training path.
    model.train()
    model.set_role_prior(role, mask, 0.85)
    reconstructed, quant_loss, _, _, _ = model(x, item_ids=ids, return_quantized=True)
    (reconstructed.square().mean() + quant_loss).backward()
    encoder = next(model.encoder.parameters())
    l2_codebook = model.rq.vq_layers[1].embed.weight
    for tensor in (encoder.grad, l2_codebook.grad):
        assert tensor is not None and torch.isfinite(tensor).all()
        assert float(tensor.abs().sum()) > 0.0
    assert model.rq.vq_layers[0].bias_epsilon <= 0
    assert model.rq.vq_layers[2].bias_epsilon <= 0


def test_mask_and_zero_mass_do_not_create_nan():
    model = _model(seed=17)
    x = torch.randn(12, 8)
    ids = torch.arange(12)
    role = torch.linspace(0.0, 1.0, 12)
    mask = torch.zeros(12, dtype=torch.bool)
    model.set_role_prior(role, mask, 0.01)
    tokens = model.get_indices(x, item_ids=ids)
    assert tokens.shape == (12, 3)
    assert torch.isfinite(model.encoder(x)).all()
