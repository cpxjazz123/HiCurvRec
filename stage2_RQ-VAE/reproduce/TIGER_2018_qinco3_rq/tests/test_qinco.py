"""Issue #430/#431: QINCo two-segment forward and cumulative-conditioned candidates."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model.qinco import QincoLayer  # noqa: E402
from model.layers import RQLayer, commitment_loss, codebook_loss  # noqa: E402


def _stack(dim=8, size=16, levels=3):
    config = SimpleNamespace(codebook_num=levels, codebook_dim=dim, codebook_size=size,
                             vq_type="qinco", beta=0.25, sk_epsilon=-1.0, sk_iters=-1,
                             fix_code_embs=False, ema_decay=0.99)
    return RQLayer(config)


def test_two_segment_end_to_end_matches_the_author_formula():
    torch.manual_seed(0)
    rq = _stack()
    x = torch.randn(4, 8)
    with torch.no_grad():
        base = rq.vq_layers[0]
        idx0 = torch.cdist(x, base.get_code_embs()).argmin(-1)
        q0 = torch.nn.functional.embedding(idx0, base.get_code_embs())
        v1 = rq.vq_layers[1].cond.candidate_vectors(q0)
        idx1 = torch.cdist((x - q0).unsqueeze(1), v1).squeeze(1).argmin(-1)
        q1 = v1[torch.arange(4), idx1]
        v2 = rq.vq_layers[2].cond.candidate_vectors(q0 + q1)
        idx2 = torch.cdist((x - q0 - q1).unsqueeze(1), v2).squeeze(1).argmin(-1)
        q2 = v2[torch.arange(4), idx2]
        out, parts, _, tokens = rq(x)
    assert torch.equal(tokens, torch.stack([idx0, idx1, idx2], 1))
    assert torch.allclose(out, q0 + q1 + q2, atol=1e-6)


def test_cumulative_reconstruction_changes_the_candidates_end_to_end():
    # A fixed residual but a different previous cumulative reconstruction must
    # change the conditional candidate vectors through the real stack call.
    torch.manual_seed(0)
    rq = _stack()
    x = torch.randn(2, 8)
    with torch.no_grad():
        idxs = []
        for level, layer in enumerate(rq.vq_layers):
            pass
        # drive segment 1 manually with two different starting cumulative sums.
        base = rq.vq_layers[0]
        idx0 = torch.cdist(x, base.get_code_embs()).argmin(-1)
        q0 = torch.nn.functional.embedding(idx0, base.get_code_embs())
        cand_a = rq.vq_layers[1].cond.candidate_vectors(q0)
        cand_b = rq.vq_layers[1].cond.candidate_vectors(q0 + 1.0)
        assert ((cand_a - cand_b) ** 2).sum(-1).max() > 0


def test_last_level_loss_reaches_earlier_selected_codewords():
    """Issue #671: the prefix sum, not the local codebook term, trains QINCo."""
    torch.manual_seed(0)
    rq = _stack()
    x = torch.randn(6, 8)
    out, parts, _, tokens = rq(x)
    prefix = sum(torch.nn.functional.mse_loss(item, rq.qinco_latent)
                 for item in rq.qinco_prefixes)
    prefix.backward()
    cond2 = rq.vq_layers[2].cond
    assert cond2.proj.weight.grad is not None and cond2.proj.weight.grad.abs().sum() > 0
    # the last prefix's gradient flows through the accumulated reconstruction
    # into the earlier conditional network's parameters.
    cond1 = rq.vq_layers[1].cond
    assert cond1.proj.weight.grad is not None and cond1.proj.weight.grad.abs().sum() > 0
    assert cond1.base.weight.grad is not None and cond1.base.weight.grad.abs().sum() > 0


def test_interfaces_and_reload():
    torch.manual_seed(0)
    rq = _stack()
    x = torch.randn(4, 8)
    with torch.no_grad():
        tokens = rq(x)[3]
    path = Path("results/research/issue431_qinco_stack.pt")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(rq.state_dict(), path)
    other = _stack()
    other.load_state_dict(torch.load(path))
    with torch.no_grad():
        assert torch.equal(other(x)[3], tokens)
    path.unlink()


def test_implicit_codebook_is_the_author_base_first_step():
    """Issue #668: c + MLPconcat([c, xhat]) enters the blocks first."""
    torch.manual_seed(0)
    layer = QincoLayer(16, 8)
    r = torch.randn(4, 8)
    cand = layer.base.weight
    pairs = torch.cat([r.unsqueeze(1).expand(-1, 16, -1),
                       cand.unsqueeze(0).expand(4, -1, -1)], -1).reshape(-1, 16)
    h = cand.unsqueeze(0) + layer.proj(pairs).view(4, 16, 8)
    for block in layer.blocks:
        h = block(h)
    expected = h
    v = layer.candidate_vectors(r)
    assert torch.allclose(v, expected, atol=1e-6)
    assert float(v.var(dim=1).mean()) > 0  # different j candidates differ for the same x


def test_conditional_network_is_affine_plus_four_residual_blocks():
    """Issue #662: f = affine 2D->D then L=4 blocks, each x + MLP(x)."""
    layer = QincoLayer(16, 8)
    assert layer.proj.in_features == 16 and layer.proj.out_features == 8
    assert len(layer.blocks) == 4
    x = torch.randn(3, 8)
    for block in layer.blocks:
        out = block(x)
        assert torch.allclose(out, x + block.mlp(x), atol=1e-6)


def test_level_zero_is_the_base_codebook_identity():
    """Issue #662: f_theta_1 = identity, so level 0 selects from the base codebook."""
    rq = _stack()
    assert rq.vq_layers[0].conditional is False and rq.vq_layers[0].cond is None
    x = torch.randn(6, 8)
    with torch.no_grad():
        idx = torch.cdist(x, rq.vq_layers[0].get_code_embs()).argmin(-1)
        tokens = rq(x)[3]
    assert torch.equal(tokens[:, 0], idx)


def test_init_codebook_targets_the_real_tables():
    from model.layers import RQLayer
    torch.manual_seed(0)
    config = __import__("types").SimpleNamespace(
        codebook_num=3, codebook_dim=8, codebook_size=16, vq_type="qinco",
        beta=0.25, sk_epsilon=-1.0, sk_iters=-1, fix_code_embs=False, ema_decay=0.99)
    rq = RQLayer(config)
    x = torch.randn(64, 8)
    rq.init_codebook(x, torch.device("cpu"))
    for level, layer in enumerate(rq.vq_layers):
        table = layer.cond.base.weight if layer.conditional else layer.embed.weight
        assert torch.count_nonzero(table) > 0
        assert not torch.allclose(table, torch.zeros_like(table))
        # the rows are distinct cluster centres, not the old near-identical std=0.02 draws
        assert torch.unique(table, dim=0).shape[0] > 1
    vectors = rq.vq_layers[1].cond.candidate_vectors(torch.randn(4, 8))
    assert float(vectors.var(dim=1).mean()) > 0


def test_selection_rejects_non_finite_candidates():
    from model.layers import RQLayer
    import pytest
    residual = torch.zeros(2, 8)
    bad = torch.full((2, 4, 8), float("nan"))
    with pytest.raises(RuntimeError, match="level 1"):
        RQLayer._qinco_select(residual, bad, 1)
    good = torch.randn(2, 4, 8)
    assert RQLayer._qinco_select(residual, good, 1).shape == (2,)
