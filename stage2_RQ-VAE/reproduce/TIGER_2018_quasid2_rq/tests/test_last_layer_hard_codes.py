"""Issue #688: the last-layer code is the per-item hard argmin in every path."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model.layers import VQLayer  # noqa: E402
from model.model import RQVAE  # noqa: E402


def _sk_layer():
    layer = VQLayer(8, 2, 0.25, 0.003, 50)
    layer.train()
    return layer


def _diverging_distances():
    # Both items prefer code 0 by distance; Sinkhorn balances them to codes 0/1.
    return torch.tensor([[0.0, 1.0], [0.05, 1.0]])


def test_training_uses_the_same_hard_code_as_evaluation():
    layer = _sk_layer()
    distances = _diverging_distances()
    old = layer.sinkhorn(layer.center_distance(distances).double(), 0.003, 50).argmax(-1)
    assert old.tolist() == [0, 1]  # the old joint assignment
    expected = distances.argmin(-1)
    got = layer._indices(distances, False)
    assert torch.equal(got, expected)


def test_code_does_not_depend_on_the_rest_of_the_batch():
    layer = _sk_layer()
    alone = torch.tensor([[0.05, 1.0]])
    together = _diverging_distances()
    code_alone = layer._indices(alone, False)
    code_together = layer._indices(together, False)[1:2]
    assert torch.equal(code_alone, code_together)


def _cfg():
    return SimpleNamespace(hidden_sizes=(8, 8), codebook_num=3, codebook_dim=4,
                           codebook_size=(8, 8, 8), beta=0.25, dropout=0.0,
                           vq_type="vq", ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=0.003, sk_iters=50)


def _independent_codes(model, batch):
    latent = model.encoder(batch)
    residual = latent
    codes = []
    for layer in model.rq.vq_layers:
        index = layer._indices(layer._distances(residual), False)
        codes.append(index)
        residual = residual - layer.embed_code(index)
    return torch.stack(codes, dim=1)


def test_real_model_training_eval_and_hamr_codes_agree_with_the_reference():
    torch.manual_seed(0)
    model = RQVAE(_cfg(), in_dim=12)
    batch = torch.randn(16, 12)
    model.train()
    _, _, _, train_tokens = model(batch)
    model.eval()
    _, _, _, eval_tokens = model(batch)
    with torch.no_grad():
        hamr_tokens = model.rq(model.encoder(batch).detach())[3]
        reference = _independent_codes(model, batch)
    assert torch.equal(train_tokens, eval_tokens)
    assert torch.equal(train_tokens, hamr_tokens)
    assert torch.equal(train_tokens, reference)


def test_permuting_the_batch_permutes_the_codes():
    torch.manual_seed(0)
    model = RQVAE(_cfg(), in_dim=12)
    batch = torch.randn(12, 12)
    perm = torch.randperm(12)
    model.train()
    _, _, _, base = model(batch)
    _, _, _, moved = model(batch[perm])
    assert torch.equal(moved, base[perm])
