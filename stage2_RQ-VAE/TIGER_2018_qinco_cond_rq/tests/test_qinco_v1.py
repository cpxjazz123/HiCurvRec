"""Issue #385: QINCo v1 conditional codebooks against the official reference.

The reference below is a line-by-line port of ``facebookresearch/Qinco``
``qinco_v1/model_qinco.py::QINCoStep`` (``decode``/``encode``) and
``qinco_v1/utils.py::assign_batch_multiple``. Our layer must reproduce its candidate
vectors for the same weights, change the candidates' relative geometry with the prefix,
and let the prefix change the selected index.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

TREE = Path("stage2_RQ-VAE/TIGER_2018_qinco_cond_rq")
sys.path.insert(0, str(TREE))
from model.layers import QincoVQLayer  # noqa: E402
from model import RQVAE  # noqa: E402


class RefQINCoStep(nn.Module):
    """Port of the reference QINCoStep with the same parameter names."""

    def __init__(self, d, K, L, h):
        super().__init__()
        self.d, self.K, self.L, self.h = d, K, L, h
        self.codebook = nn.Embedding(K, d)
        self.MLPconcat = nn.Linear(2 * d, d)
        for l in range(L):
            block = nn.Sequential(nn.Linear(d, h, bias=False), nn.ReLU(), nn.Linear(h, d, bias=False))
            self.add_module(f"residual_block{l}", block)

    def decode(self, xhat, codes):
        zqs = self.codebook(codes)
        cc = torch.concatenate((zqs, xhat), 1)
        zqs = zqs + self.MLPconcat(cc)
        for l in range(self.L):
            block = getattr(self, f"residual_block{l}")(zqs)
            zqs = zqs + block
        return zqs

    def encode_candidates(self, xhat):
        zqs = self.codebook.weight
        K, d = zqs.shape
        bs, _ = xhat.shape
        zqs_r = zqs.repeat(bs, 1, 1).reshape(bs * K, d)
        xhat_r = xhat.reshape(bs, 1, d).repeat(1, K, 1).reshape(bs * K, d)
        cc = torch.concatenate((zqs_r, xhat_r), 1)
        zqs_r = zqs_r + self.MLPconcat(cc)
        for l in range(self.L):
            block = getattr(self, f"residual_block{l}")(zqs_r)
            zqs_r = zqs_r + block
        return zqs_r.reshape(bs, K, d)


def _load_ref_from_ours(ours: QincoVQLayer, ref: RefQINCoStep):
    """Copy our layer's weights into the reference port (read-only check direction)."""
    with torch.no_grad():
        ref.codebook.weight.copy_(ours.embed.weight)
        ref.MLPconcat.weight.copy_(ours.mlp_concat.weight)
        ref.MLPconcat.bias.copy_(ours.mlp_concat.bias)
        for l in range(len(ours.residual_blocks)):
            block = getattr(ref, f"residual_block{l}")
            block[0].weight.copy_(ours.residual_blocks[l][0].weight)
            block[2].weight.copy_(ours.residual_blocks[l][2].weight)


def _load_ours_from_ref(ours: QincoVQLayer, ref: RefQINCoStep):
    with torch.no_grad():
        ours.embed.weight.copy_(ref.codebook.weight)
        ours.mlp_concat.weight.copy_(ref.MLPconcat.weight)
        ours.mlp_concat.bias.copy_(ref.MLPconcat.bias)
        for l in range(len(ours.residual_blocks)):
            block = getattr(ref, f"residual_block{l}")
            ours.residual_blocks[l][0].weight.copy_(block[0].weight)
            ours.residual_blocks[l][2].weight.copy_(block[2].weight)


def _layer(K=16, d=32, L=2, h=32, sk=-1.0):
    return QincoVQLayer(K, d, 0.25, sk, -1, l_blocks=L, hidden=h)


def test_candidates_match_the_reference_for_fixed_weights():
    torch.manual_seed(3)
    ours = _layer()
    ref = RefQINCoStep(32, 16, 2, 32)
    _load_ours_from_ref(ours, ref)
    xhat = torch.randn(5, 32)
    with torch.no_grad():
        mine = ours._candidates(xhat)
        theirs = ref.encode_candidates(xhat)
    assert torch.allclose(mine, theirs, atol=1e-6)


def _trained_like(layer, seed):
    """Perturb the zero-initialised conditional paths so the prefix is in play."""
    gen = torch.Generator().manual_seed(seed)

    def noise(t):
        return torch.randn(t.shape, generator=gen, dtype=t.dtype) * 0.1

    with torch.no_grad():
        layer.mlp_concat.weight.copy_(noise(layer.mlp_concat.weight))
        layer.mlp_concat.bias.copy_(noise(layer.mlp_concat.bias))
        for block in layer.residual_blocks:
            block[2].weight.copy_(noise(block[2].weight))
    return layer


def test_prefix_changes_relative_candidate_geometry():
    torch.manual_seed(4)
    layer = _trained_like(_layer(), 4)
    p1, p2 = torch.zeros(1, 32), torch.ones(1, 32)
    with torch.no_grad():
        c1 = layer._candidates(p1)[0]
        c2 = layer._candidates(p2)[0]
        rel1 = (c1.unsqueeze(0) - c1.unsqueeze(1))
        rel2 = (c2.unsqueeze(0) - c2.unsqueeze(1))
    # The same prefix shift would leave the pairwise differences identical.
    assert not torch.allclose(rel1, rel2, atol=1e-6)


def test_prefix_changes_the_selected_index():
    torch.manual_seed(5)
    layer = _trained_like(_layer(), 5)
    x = torch.randn(1, 32)
    picks = set()
    for p in (torch.zeros(1, 32), torch.ones(1, 32) * 3.0, torch.full((1, 32), -3.0)):
        with torch.no_grad():
            _, _, _, idx = layer(x - p, p, False)
        picks.add(int(idx.item()))
    assert len(picks) > 1


def _cfg():
    return SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(16, 16, 16),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_forward_round_trip_and_shapes():
    model = RQVAE(_cfg(), in_dim=32)
    x = torch.randn(7, 32)
    q, quant_loss, unused, indices = model.rq(x)
    assert q.shape == x.shape and indices.shape == (7, 3)
    assert indices[:, 0].max().item() < 16 and indices[:, 1].max().item() < 16
    assert torch.isfinite(quant_loss)
    # Reload through a fresh module must yield the same indices for the same weights.
    clone = RQVAE(_cfg(), in_dim=32)
    clone.load_state_dict(model.state_dict())
    q2, _, _, idx2 = clone.rq(x)
    assert torch.equal(indices, idx2)


def test_per_level_reconstruction_loss_and_shared_selection():
    """Issue #388: the training loss is the per-level reconstruction and the codes are
    the same argmin selections used by the SID export, before and after a reload."""
    model = RQVAE(_cfg(), in_dim=32)
    x = torch.randn(9, 32)
    q, quant_loss, _, idx1 = model.rq(x)
    loss, recon = model.compute_loss(x, q, quant_loss)
    assert torch.isfinite(loss) and loss > 0 and torch.isfinite(recon)
    level = model.rq.last_level_reconstructions
    assert len(level) == 3
    with torch.no_grad():
        _, _, _, idx2 = model.rq(x)
    assert torch.equal(idx1, idx2)
    clone = RQVAE(_cfg(), in_dim=32)
    clone.load_state_dict(model.state_dict())
    with torch.no_grad():
        _, _, _, idx3 = clone.rq(x)
    assert torch.equal(idx1, idx3)


def test_two_pass_reconstruction_matches_the_reference_and_carries_gradients():
    """Issue #390: stage-1 indices, stage-2 differentiable rebuild per the author's chain."""
    torch.manual_seed(11)
    model = RQVAE(_cfg(), in_dim=32)
    x = torch.randn(6, 32)
    _, _, _, indices = model.rq(x)
    with torch.no_grad():
        ours = model.rq.last_level_reconstructions
    rq = model.rq
    # Reference chain: xh_m = xh_{m-1} + step_m.decode(xh_{m-1}, idx_m), step 0 is the codebook.
    ref_steps = []
    for level, layer in enumerate(rq.vq_layers[1:], start=1):
        ref = RefQINCoStep(32, 16, 2, 32)
        _load_ref_from_ours(layer, ref)
        ref_steps.append(ref)
    xh = torch.zeros(6, 32)
    level = 0
    ours_levels = []
    for layer in rq.vq_layers:
        if level == 0:
            xh = xh + layer.get_code_embs()[indices[:, 0]]
        else:
            xh = xh + ref_steps[level - 1].decode(xh, indices[:, level])
        ours_levels.append(xh.clone())
        level += 1
    for mine, ref in zip(ours, ours_levels):
        assert torch.allclose(mine, ref, atol=1e-5)
    # Backprop the last level only: the earlier selected codewords get gradient through
    # the later conditional input.
    last = rq.last_level_reconstructions[-1]
    loss = ((last - rq.last_input) ** 2).mean()
    loss.backward()
    g0 = rq.vq_layers[0].embed.weight.grad
    selected = indices[:, 0].unique()
    assert g0 is not None and g0[selected].abs().sum() > 0
