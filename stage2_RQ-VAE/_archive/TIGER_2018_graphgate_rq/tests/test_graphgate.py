"""Issue #490: fragmentation gate, weighted loss and trainer wiring."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.csgraph import connected_components

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import graphgate as GG  # noqa: E402
from model import RQVAE  # noqa: E402


def _config(dim=8):
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=dim, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_alpha_zero_gives_unit_weights_everywhere():
    y = np.array([-2.0, 0.0, 1.5, 3.0])
    valid = np.array([True, True, True, False])
    degree = np.array([4, 4, 4, 1])
    g, raw = GG.gating_weights(y, valid, degree, alpha=0.0)
    assert np.allclose(g[valid], 1.0) and np.allclose(raw[valid], 0.5)
    assert g[3] == 1.0


def test_the_gate_is_normalised_clipped_and_monotone():
    y = np.array([-3.0, -1.0, 0.0, 1.0, 3.0, 0.5])
    valid = np.ones(6, dtype=bool)
    degree = np.full(6, 4)
    g, _ = GG.gating_weights(y, valid, degree)
    assert abs(float(g[valid].mean()) - 1.0) < 1e-9
    assert np.all(g >= GG.CLIP_LOW) and np.all(g <= GG.CLIP_HIGH)
    order = np.argsort(y)
    assert np.all(np.diff(g[order]) < 0.0)


def test_lower_fragmentation_at_equal_degree_gets_a_higher_weight():
    # Independent fragmentations: a 4-ring neighbourhood is one component
    # (f=0), two separated edges are two components (f=1-2/4=0.5).
    ring = sparse.csr_matrix((np.ones(8), ([0, 1, 1, 2, 2, 3, 3, 0],
                                           [1, 0, 2, 1, 3, 2, 0, 3])), shape=(4, 4))
    split = sparse.csr_matrix((np.ones(4), ([0, 1, 2, 3], [1, 0, 3, 2])), shape=(4, 4))
    def frag(matrix):
        n, labels = connected_components(matrix, directed=False)
        return 1.0 - np.bincount(labels).max() / 4.0
    assert frag(ring) == 0.0 and frag(split) == 0.5
    y = np.array([frag(ring), frag(split)])
    valid = np.ones(2, dtype=bool)
    g, _ = GG.gating_weights(y, valid, np.array([4, 4]), alpha=0.0)
    assert np.allclose(g, 1.0)
    # With the real alpha the standardized fragmentation is monotone: the ring
    # (lower fragmentation) must receive the larger weight.
    y_std = np.array([0.0, 1.0])
    g2, _ = GG.gating_weights(y_std, valid, np.array([4, 4]))
    assert g2[0] > g2[1]


def test_the_real_gate_is_hash_bound_and_normalised():
    stats = json.loads((ROOT / "results/research/issue490/graphgate_stats.json").read_text())
    path = ROOT / stats["gate_path"]
    assert GC._sha256(path) == stats["gate_sha256"] == GG.GATE_SHA256
    gate = GG.GraphGate(path)
    assert abs(float(gate.g[gate.valid].mean()) - 1.0) < 1e-6
    assert np.all(gate.g[~gate.valid] == 1.0)
    assert abs(float(gate.alpha) - 0.5) < 1e-12


def test_unit_weights_reduce_to_the_unweighted_huber():
    torch.manual_seed(7)
    head = GC.build_readout(8, 3)
    x = torch.randn(11, 8)
    target = torch.randn(11, 3)
    valid = torch.ones(11, dtype=torch.bool)
    weights = torch.ones(11)
    a = GC.graph_coordinate_loss(head, x, target, valid, weight=1.0)
    b = GG.weighted_coordinate_loss(head, x, target, valid, weights, weight=1.0)
    assert torch.allclose(a, b, atol=1e-6)


def test_the_weighted_loss_gradient_reaches_the_encoder():
    torch.manual_seed(9)
    model = RQVAE(_config(), in_dim=8)
    head = GC.build_readout(8, 3)
    x = torch.randn(12, 8)
    reconstructed, quant, _, _, quantized = model(x, return_quantized=True)
    base, _ = model.compute_loss(x, reconstructed, quant)
    weights = torch.linspace(0.5, 1.5, 12)
    aux = GG.weighted_coordinate_loss(head, quantized, torch.zeros(12, 3),
                                      torch.ones(12, dtype=torch.bool), weights, weight=0.02)
    (base + aux).backward()
    assert any(name.startswith("encoder.") and float(p.grad.abs().sum()) > 0.0
               for name, p in model.named_parameters() if p.grad is not None)
    assert head.weight.grad is not None


def test_checkpoint_reload_reproduces_the_gated_audit(tmp_path):
    torch.manual_seed(11)
    model = RQVAE(_config(), in_dim=8)
    head = GC.build_readout(8, 3)
    opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=1e-3)
    x = torch.randn(13, 8)
    target = torch.randn(13, 3)
    valid = torch.ones(13, dtype=torch.bool)
    weights = torch.linspace(0.6, 1.6, 13)
    for _ in range(2):
        _, quant, _, _, quantized = model(x, return_quantized=True)
        loss = GG.weighted_coordinate_loss(head, quantized, target, valid, weights)
        opt.zero_grad()
        loss.backward()
        opt.step()
    path = tmp_path / "m.pth"
    torch.save({"state_dict": model.state_dict()}, path)
    with torch.no_grad():
        expected = float(GG.weighted_coordinate_loss(
            head, model(x, return_quantized=True)[4], target, valid, weights))
    clone = RQVAE(_config(), in_dim=8)
    clone.load_state_dict(torch.load(path, map_location="cpu")["state_dict"])
    with torch.no_grad():
        actual = float(GG.weighted_coordinate_loss(
            head, clone(x, return_quantized=True)[4], target, valid, weights))
    assert abs(actual - expected) < 1e-6


def test_the_coordinate_target_is_resolved_from_the_strong_repo_marker():
    """Regression: a nested results/results mirror must not capture the root."""
    import train_rqvae as T
    assert (T.REPO_ROOT / "stage2_RQ-VAE" / "baseline").is_dir()
    assert T.COORD_TARGET.is_file()
    assert T._sha256_file(T.COORD_TARGET) == T.GC.TARGET_SHA256
