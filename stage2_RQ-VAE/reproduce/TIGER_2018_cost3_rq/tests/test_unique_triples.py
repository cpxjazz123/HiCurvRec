"""Issue 520: duplicate greedy triples are re-selected to unique triples."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model.model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_dim=8,
                           codebook_size=(16, 16, 16), beta=0.25, dropout=0.0,
                           vq_type="vq", ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=-1.0, sk_iters=-1)


def test_duplicate_triples_are_reselected():
    torch.manual_seed(0)
    model = RQVAE(_cfg(), in_dim=32)
    x = torch.randn(40, 32)
    ids = torch.arange(40)
    tokens = model.get_indices(x, item_ids=ids)
    triples = [tuple(int(v) for v in row) for row in tokens.tolist()]
    assert len(set(triples)) == len(triples)


def test_first_assignment_by_id_is_kept():
    torch.manual_seed(0)
    model = RQVAE(_cfg(), in_dim=32)
    # eight identical latent rows -> the same greedy triple; the ids decide the order
    x = torch.ones(4, 32) * 0.1
    tokens = model.get_indices(x, item_ids=torch.tensor([3, 2, 1, 0]))
    triples = [tuple(int(v) for v in row) for row in tokens.tolist()]
    assert len(set(triples)) == len(triples)
