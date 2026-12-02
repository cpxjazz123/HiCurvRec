"""Known-answer, prefix-mask and gradient tests for issue #376."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(TREE))
import finehop as F  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=-1.0, sk_iters=-1)


def _write_support(path, rows, n_items):
    indptr = np.zeros(n_items + 1, dtype="<i8")
    indices, weights = [], []
    for anchor in range(n_items):
        row = rows.get(anchor, [])
        for item, weight in row:
            indices.append(item)
            weights.append(weight)
        indptr[anchor + 1] = indptr[anchor] + len(row)
    indices = np.asarray(indices, dtype="<i4")
    weights = np.asarray(weights, dtype="<f4")
    item_ids = np.arange(n_items, dtype="<i8")
    digest = F.support_digest(indptr, indices, weights, item_ids)
    np.savez(path, indptr=indptr, indices=indices, weights=weights, item_ids=item_ids,
             train_sha256=np.asarray(F.TRAIN_SHA256), items_sha256=np.asarray(F.ITEMS_SHA256),
             graph_sha256=np.asarray(F.GRAPH_SHA256), content_digest=np.asarray(digest))
    return path


def test_full_support_known_answers():
    sequences = [[0, 1, 2], [0, 1], [2, 1]]
    edges = F.transition_edges(sequences, 4)
    assert edges.tolist() == [[0, 1, 2], [1, 2, 2]]
    indptr, indices, weights = F.full_support(edges, 4)
    rows = {}
    for anchor in range(4):
        rows[anchor] = list(zip(indices[indptr[anchor]:indptr[anchor + 1]].tolist(),
                                weights[indptr[anchor]:indptr[anchor + 1]].tolist()))
    assert rows[0] == [(1, 1.0), (2, 0.25)]
    assert rows[1] == [(0, 0.5), (2, 0.5)]
    assert rows[2] == [(0, 0.25), (1, 1.0)]
    assert rows[3] == []


def test_prefix_mask_before_top32(tmp_path):
    # anchor 0 has five supports; only three share h1, only two share h1&h2.
    rows = {0: [(1, 0.1), (2, 0.2), (3, 0.3), (4, 0.4), (5, 0.5)]}
    path = _write_support(tmp_path / "support.npz", rows, 6)
    model = RQVAE(_cfg(), in_dim=8)
    diffusion = F.PrefixDiffusion(ROOT, torch.zeros(6, 8), torch.device("cpu"),
                                  support_path=path, support_digest=None)
    h1 = np.array([0, 0, 1, 0, 1, 0])
    h2 = np.array([0, 0, 0, 0, 1, 1])
    ids, probs, mask = diffusion._filtered_support(np.array([0]), h1, h2, 2)
    assert ids[0, :3].tolist() == [5, 3, 1]       # same h1, ordered by descending weight
    assert np.allclose(probs[0, :3], [0.5 / 0.9, 0.3 / 0.9, 0.1 / 0.9], atol=1e-6)
    ids3, probs3, mask3 = diffusion._filtered_support(np.array([0]), h1, h2, 3)
    assert ids3[0, :2].tolist() == [3, 1]         # same h1 & h2
    assert mask3[0].sum() == 2


def test_single_support_row_is_skipped(tmp_path):
    path = _write_support(tmp_path / "support.npz", {0: [(1, 1.0)]}, 2)
    model = RQVAE(_cfg(), in_dim=8)
    diffusion = F.PrefixDiffusion(ROOT, torch.zeros(2, 8), torch.device("cpu"),
                                  support_path=path, support_digest=None)
    ids, _, mask = diffusion._filtered_support(np.array([0]), np.array([0, 0]),
                                               np.array([0, 0]), 2)
    assert mask.sum() == 0


def test_kl_known_answer():
    q_anchor = torch.tensor([[1.0, 0.0]])
    q_support = torch.tensor([[[0.9, 0.1], [0.1, 0.9]]])
    probs = torch.tensor([[1.0, 0.0]])
    mask = torch.tensor([[True, True]])
    loss, valid = F.diffusion_kl(q_anchor, q_support, probs, mask)
    assert abs(float(loss) - 0.10536051565782628) < 1e-6
    assert bool(valid.all())


def test_gradient_routing(tmp_path):
    torch.manual_seed(5)
    rows = {0: [(1, 0.5), (2, 0.3), (3, 0.2)],
            1: [(0, 0.5), (2, 0.3), (3, 0.2)]}
    path = _write_support(tmp_path / "support.npz", rows, 4)
    model = RQVAE(_cfg(), in_dim=8)
    diffusion = F.PrefixDiffusion(ROOT, torch.zeros(4, 8), torch.device("cpu"),
                                  support_path=path, support_digest=None)
    loss, stats = diffusion.loss(model, torch.tensor([0, 1]), weight=1.0)
    assert torch.isfinite(loss) and stats["l2_valid"] > 0 and stats["l3_valid"] > 0
    loss.backward()
    encoder = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    assert encoder and any(float(g.abs().sum()) > 0 for g in encoder)
    first = model.rq.vq_layers[0].get_code_embs().grad
    assert first is None or float(first.abs().sum()) == 0.0
    second = model.rq.vq_layers[1].get_code_embs().grad
    third = model.rq.vq_layers[2].get_code_embs().grad
    assert second is not None and float(second.abs().sum()) > 0
    assert third is not None and float(third.abs().sum()) > 0


def test_zero_weight_is_a_noop(tmp_path):
    path = _write_support(tmp_path / "support.npz", {0: [(1, 1.0), (2, 1.0)]}, 3)
    model = RQVAE(_cfg(), in_dim=8)
    diffusion = F.PrefixDiffusion(ROOT, torch.zeros(3, 8), torch.device("cpu"),
                                  support_path=path, support_digest=None)
    loss, stats = diffusion.loss(model, torch.tensor([0]), weight=0.0)
    assert float(loss) == 0.0 and stats["l2_valid"] == 0 and stats["l3_valid"] == 0
    assert all(p.grad is None for p in model.parameters())
