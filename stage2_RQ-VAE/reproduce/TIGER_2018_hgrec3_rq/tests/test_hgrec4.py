"""Issue #724: HG-Rec differential capacities, chunk shares and reference checks."""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import train_rqvae  # noqa: E402
from hyper_rq import _ball, _log0, _poincare_dist, _squared_poincare  # noqa: E402
from losses import build_loss, reconstruction_loss  # noqa: E402
from losses.quantization import quantization_total  # noqa: E402
from model import RQVAE  # noqa: E402


def _small_cfg():
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=3,
                           codebook_size=(4, 4, 4), codebook_dim=4,
                           dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
                           fix_code_embs=False, sk_epsilon=-1.0, sk_iters=-1)


def _chunked(base, batch, sizes, *, old=False, beta=0.25):
    model = copy.deepcopy(base)
    criterion = build_loss(SimpleNamespace(beta=beta))
    total_items = batch.shape[0]
    accumulated = 0.0
    start = 0
    for size in sizes:
        chunk = batch[start:start + size]
        start += size
        reconstructed, parts, _, _ = model(chunk)
        loss, _ = criterion(reconstructed, chunk, parts)
        share = (loss / len(sizes) if old
                 else train_rqvae.chunk_loss_share(loss, chunk.shape[0], total_items))
        share.backward()
        accumulated += float(share.detach())
    grads = {name: parameter.grad.clone()
             for name, parameter in model.named_parameters()
             if parameter.grad is not None}
    return accumulated, grads


def _single(base, batch, beta=0.25):
    model = copy.deepcopy(base)
    criterion = build_loss(SimpleNamespace(beta=beta))
    reconstructed, parts, _, _ = model(batch)
    loss, _ = criterion(reconstructed, batch, parts)
    loss.backward()
    grads = {name: parameter.grad.clone()
             for name, parameter in model.named_parameters()
             if parameter.grad is not None}
    return float(loss.detach()), grads


def _maxdiff(left, right):
    assert set(left) == set(right)
    return max(float((left[name] - right[name]).abs().max()) for name in left)


def test_differential_capacity_config_and_weights():
    assert tuple(train_rqvae.CODEBOOK_SIZE) == (64, 128, 256)
    model = RQVAE(train_rqvae._tokenizer_config(), in_dim=32)
    assert [tuple(layer.get_code_embs().shape) for layer in model.rq.vq_layers] == [
        (64, 32), (128, 32), (256, 32)]


def test_init_and_export_ranges_with_differential_capacity():
    torch.manual_seed(0)
    model = RQVAE(train_rqvae._tokenizer_config(), in_dim=32)
    x = torch.randn(256, 32) * 0.05
    model.init_codebook(x)
    assert len(model.rq.last_init_stats) == 3
    assert all(stat["level_unique"] > 0 for stat in model.rq.last_init_stats)
    tokens = model.get_indices(x)
    assert tokens.shape == (256, 3)
    assert int(tokens[:, 0].max()) < 64
    assert int(tokens[:, 1].max()) < 128
    assert int(tokens[:, 2].max()) < 256
    sid = train_rqvae._extend_collisions(tokens.numpy(), [64, 128, 256])
    assert sid.shape == (256, 4)
    assert int(sid[:, 3].min()) >= 448
    assert len(set(map(tuple, sid))) == len(sid)
    duplicate = np.array([[0, 0, 0], [0, 0, 0], [63, 127, 255]])
    extended = train_rqvae._extend_collisions(duplicate, [64, 128, 256])
    assert extended[:, 3].tolist() == [448, 449, 448]
    assert len(set(map(tuple, extended))) == len(extended)
    clone = RQVAE(train_rqvae._tokenizer_config(), in_dim=32)
    clone.load_state_dict(model.state_dict())
    assert torch.equal(tokens, clone.get_indices(x))


def test_single_card_chunk_share_matches_one_batch():
    torch.manual_seed(1)
    base = RQVAE(_small_cfg(), in_dim=4).eval()
    batch = torch.tensor([[0.05, -0.10, 0.00, 0.02],
                          [1.00, -2.00, 0.50, 0.30],
                          [4.00, 3.00, -5.00, 2.00]]) * 0.1
    expected_loss, expected = _single(base, batch)
    for sizes in ((2, 1), (1, 2), (3,)):
        got_loss, got = _chunked(base, batch, sizes)
        assert abs(got_loss - expected_loss) <= 1e-6
        assert _maxdiff(got, expected) <= 1e-6
    old_loss, old = _chunked(base, batch, (2, 1), old=True)
    assert abs(old_loss - expected_loss) > 1e-4
    assert _maxdiff(old, expected) > 1e-6


def test_quantization_uses_paper_sum_and_q_plus_beta_c():
    parts = [(torch.tensor(1.0), torch.tensor(2.0)),
             (torch.tensor(3.0), torch.tensor(4.0))]
    paper = (2.0 + 0.25 * 1.0) + (4.0 + 0.25 * 3.0)
    author_mean = ((1.0 + 0.25 * 2.0) + (3.0 + 0.25 * 4.0)) / 2.0
    assert abs(float(quantization_total(parts, 0.25)) - paper) <= 1e-7
    assert abs(paper - author_mean) > 1.0
    # Table 6: beta = 0.5 on Instruments (the formula test above stays beta-parametric).
    assert abs(train_rqvae.BETA - 0.5) <= 1e-12


def test_reconstruction_scale_is_one_while_quantization_uses_calibrated_scale():
    torch.manual_seed(2)
    a = torch.randn(5, 8) * 0.01
    b = torch.randn(5, 8) * 0.01
    assert torch.allclose(reconstruction_loss(a, b),
                          _squared_poincare(_ball(a), _ball(b)).mean(), atol=1e-7)
    rq = RQVAE(_small_cfg(), in_dim=4).rq
    x = torch.randn(16, 4) * 0.05
    rq.init_codebook(x, torch.device("cpu"))
    assert rq.radial_scale != 1.0
    _, parts, _, _ = rq(x)
    picked = rq.vq_layers[0].get_code_embs()[
        _poincare_dist(x, rq.vq_layers[0].get_code_embs(),
                       rq.radial_scale, rq.radial_scale).argmin(-1)]
    ball_x = _ball(x, radial_scale=rq.radial_scale)
    ball_p = _ball(picked, radial_scale=rq.radial_scale)
    expected_commit = _squared_poincare(ball_x, ball_p.detach()).mean()
    expected_book = _squared_poincare(ball_x.detach(), ball_p).mean()
    assert torch.allclose(parts[0][0], expected_commit, atol=1e-6)
    assert torch.allclose(parts[0][1], expected_book, atol=1e-6)


def _author_quantized(rq, x):
    """The author's direct STE: x + (q - x).detach() at every layer."""
    residual = x
    cumulative = torch.zeros_like(x)
    for layer in rq.vq_layers:
        cost = _poincare_dist(residual, layer.get_code_embs(),
                              rq.radial_scale, rq.radial_scale)
        idx = cost.argmin(-1)
        picked = layer.get_code_embs()[idx]
        x_res = residual + (picked - residual).detach()
        cumulative = cumulative + x_res
        residual = residual - x_res
    return cumulative


def test_ste_gain_is_a_documented_adaptation():
    """The paper fixes Eq. (7)'s forward; the 1/n gain is the framework's STE choice.

    The author's direct STE gives every layer a unit path, so the tangent
    subtraction cancels all but the first layer; the candidate's 1/n gain keeps
    deeper commitment terms connected to the encoder (issue #544).  This test
    records both gradients rather than silently equating them.
    """
    torch.manual_seed(3)
    rq = RQVAE(_small_cfg(), in_dim=4).rq
    rq._set_radial_scale(1.0)
    x0 = torch.randn(2, 4) * 0.05
    x1 = x0.clone().requires_grad_()
    candidate_q, _, _, _ = rq(x1)
    candidate_q.sum().backward()
    candidate_grad = x1.grad.detach().clone()

    x2 = x0.clone().requires_grad_()
    author_q = _author_quantized(rq, x2)
    author_q.sum().backward()
    author_grad = x2.grad.detach().clone()

    assert torch.allclose(candidate_q, author_q, atol=1e-6)
    assert torch.isfinite(candidate_grad).all() and torch.isfinite(author_grad).all()
    assert float(author_grad.mean()) > float(candidate_grad.mean())
