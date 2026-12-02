"""Issue #401: R3-VAE on the original TIGER baseline (no inherited behaviour term)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

TREE = Path("stage2_RQ-VAE/TIGER_2018_r3b_rq")
sys.path.insert(0, str(TREE))
from model.layers import R3VQLayer  # noqa: E402


def _layer(vocab=8):
    layer = R3VQLayer(vocab, 16, 0.25, -1.0, -1)
    torch.manual_seed(3)
    with torch.no_grad():
        layer.embed.weight.copy_(torch.randn(vocab, 16))
        layer.ref.copy_(torch.randn(16))
    return layer


def test_full_denominator_and_original_weights():
    layer = _layer()
    layer.R3_TAU = 1.0
    x = torch.randn(2, 16)
    with torch.no_grad():
        score = layer.scores(x.view(-1, 16))
        w_full = F.softmax(score / layer.R3_TAU, dim=-1)
        top = torch.topk(w_full, 2, dim=-1)
    assert top.values.sum(-1).max().item() < 1.0
    # A dropped code's change still moves the kept weights (global denominator).
    drop = [i for i in range(layer.n_embed) if i not in top.indices[0].tolist()][0]
    with torch.no_grad():
        layer.embed.weight[drop].add_(1.0)
        score2 = layer.scores(x.view(-1, 16))
        w2 = F.softmax(score2 / layer.R3_TAU, dim=-1)
        after = torch.gather(w2, 1, top.indices)
    assert not torch.equal(top.values, after)


def test_arm_has_no_behaviour_term_and_trains_the_encoder():
    src = (TREE / "train_rqvae.py").read_text()
    for marker in ("behavior_contrastive", "pair_cycle", "curvature_guided_pairs",
                   "behavior_weight", "beh"):
        assert marker not in src, marker
    from types import SimpleNamespace
    from model import RQVAE
    cfg = SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(16, 16, 16),
                          codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                          ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
    model = RQVAE(cfg, in_dim=32)
    x = torch.randn(8, 32)
    z = model.encoder(x)          # the trainer quantises the encoder output, not the raw input
    q, parts, _, idx = model.rq(z)
    from losses.quantization import quantization_total
    loss = F.mse_loss(q, z) + quantization_total(parts, 0.25)
    loss.backward()
    enc = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    assert enc and torch.cat([g.abs().flatten() for g in enc]).sum() > 0
    assert idx.shape == (8, 3)
