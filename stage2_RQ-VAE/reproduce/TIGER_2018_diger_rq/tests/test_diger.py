"""DIGER (AutoSigmaGumbel) alignment tests: same input, codebook, noise, gradient.

Every reference call imports the archived author file directly; the candidate is
the tree's ``model.auto_sigma`` / ``model.diger`` path.  The tests are the red
half of issue #775: they fail until the mechanism is wired, and they pin the
author's formulas rather than a re-derived approximation.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(TREE / "tests"))

from diger_reference import AUTHOR, TAU, single_forward, three_layer_forward  # noqa: E402
from distances import build_distance  # noqa: E402
from losses import build_loss, quantization_total  # noqa: E402
from model.auto_sigma import AutoSigmaGumbel  # noqa: E402
from model.layers import RQLayer  # noqa: E402
from model.model import RQVAE  # noqa: E402

ATOL = 1e-6
# The candidate's distance registry and the author's l2 branch sum the same
# three terms in a different order; the 3-level sigma VJP shows 2.0e-6 of
# float32 roundoff, so the full-stack gradient comparison uses 1e-5.  The
# single-module formulas still use ATOL.
STACK_ATOL = 1e-5


def candidate_single(logits, sigma, seed, *, hard, training=True):
    module = AutoSigmaGumbel({"initial_sigma": 1.0})
    module.sigma.data.fill_(float(sigma))
    module.train(training)
    torch.manual_seed(seed)
    ret, sigma_value = module(logits, tau=TAU, hard=hard, dim=-1)
    return ret, sigma_value, module


def assert_close(name, actual, expected, atol=ATOL):
    if not torch.allclose(actual, expected, atol=atol, rtol=0):
        delta = (actual - expected).abs().max().item()
        raise AssertionError(f"{name}: max_abs_error={delta:.3e} > {atol:.1e}")


def quantizer_config(dim, size):
    return SimpleNamespace(
        codebook_num=3,
        codebook_dim=dim,
        codebook_size=(size, size, size),
        beta=0.25,
        vq_type="diger",
        ema_decay=0.99,
        fix_code_embs=False,
        sk_epsilon=0.0,
        sk_iters=0,
    )


def test_single_forward_hard_matches_author():
    torch.manual_seed(11)
    base = torch.randn(9, 17)
    up = torch.randn(9, 17)
    ref_logits = base.clone().requires_grad_(True)
    cand_logits = base.clone().requires_grad_(True)

    ref_ret, ref_sigma, ref_mod = single_forward(ref_logits, 1.0, 123, hard=True)
    cand_ret, cand_sigma, cand_mod = candidate_single(cand_logits, 1.0, 123, hard=True)

    assert_close("hard.ret", cand_ret, ref_ret)
    assert_close("hard.sigma", cand_sigma, ref_sigma)
    (ref_ret * up).sum().backward()
    (cand_ret * up).sum().backward()
    assert_close("hard.logits.grad", cand_logits.grad, ref_logits.grad)
    assert_close("hard.sigma.grad", cand_mod.sigma.grad, ref_mod.sigma.grad)


def test_single_forward_soft_matches_author():
    torch.manual_seed(12)
    base = torch.randn(7, 13)
    up = torch.randn(7, 13)
    ref_logits = base.clone().requires_grad_(True)
    cand_logits = base.clone().requires_grad_(True)

    ref_ret, ref_sigma, ref_mod = single_forward(ref_logits, 0.75, 321, hard=False)
    cand_ret, cand_sigma, cand_mod = candidate_single(cand_logits, 0.75, 321, hard=False)

    assert_close("soft.ret", cand_ret, ref_ret)
    assert_close("soft.sigma", cand_sigma, ref_sigma)
    (ref_ret * up).sum().backward()
    (cand_ret * up).sum().backward()
    assert_close("soft.logits.grad", cand_logits.grad, ref_logits.grad)
    assert_close("soft.sigma.grad", cand_mod.sigma.grad, ref_mod.sigma.grad)


def test_single_forward_eval_is_deterministic_argmax():
    torch.manual_seed(13)
    logits = torch.randn(6, 11)
    ref_ret, ref_sigma, _ = single_forward(logits.clone(), 1.0, 999, hard=True, training=False)
    cand_ret, cand_sigma, _ = candidate_single(logits.clone(), 1.0, 999, hard=True, training=False)
    assert_close("eval.ret", cand_ret, ref_ret)
    assert_close("eval.sigma", cand_sigma, ref_sigma)
    expected = F.one_hot(logits.argmax(-1), logits.shape[-1]).to(logits.dtype)
    assert torch.equal(cand_ret, expected)


def test_uncertainty_loss_dual_segment_matches_author():
    for task_value in (0.5, 1.999, 2.0, 5.0):
        for sigma_value in (-1.0, 0.0, 1.0):
            task = torch.tensor(task_value)
            ref_sigma = torch.tensor(sigma_value, requires_grad=True)
            cand_sigma = torch.tensor(sigma_value, requires_grad=True)
            ref = AUTHOR.AutoSigmaGumbel.compute_uncertainty_loss(task, ref_sigma, reg_weight=1.0)
            cand = AutoSigmaGumbel.compute_uncertainty_loss(task, cand_sigma, reg_weight=1.0)
            assert_close(f"uncertainty({task_value},{sigma_value})", cand, ref, atol=1e-7)
            ref.backward()
            cand.backward()
            assert_close(f"uncertainty.grad({task_value},{sigma_value})",
                         cand_sigma.grad, ref_sigma.grad, atol=1e-7)


def test_three_layer_quantizer_matches_author():
    torch.manual_seed(21)
    batch, dim, size = 6, 8, 16
    x_base = torch.randn(batch, dim)
    books_base = [torch.randn(size, dim) for _ in range(3)]
    sigmas = [1.0, 0.5, -0.25]
    up = torch.randn(batch, dim)

    ref_x = x_base.clone().requires_grad_(True)
    ref_books = [book.clone().requires_grad_(True) for book in books_base]
    ref_rq, ref_xq, ref_loss, ref_idx, ref_sigma = three_layer_forward(
        ref_x, ref_books, sigmas, 2026)

    cand_x = x_base.clone().requires_grad_(True)
    rq = RQLayer(quantizer_config(dim, size), distance=build_distance())
    for layer, book, sigma in zip(rq.vq_layers, books_base, sigmas):
        layer.embed.weight.data.copy_(book)
        layer.auto_sigma_module.sigma.data.fill_(float(sigma))
    rq.train()
    torch.manual_seed(2026)
    cand_xq, parts, _, cand_idx = rq(cand_x)
    cand_loss = quantization_total(parts, 0.25)
    cand_sigma = rq.mean_sigma()

    assert_close("stack.x_q", cand_xq, ref_xq)
    assert_close("stack.loss", cand_loss, ref_loss)
    assert_close("stack.sigma", cand_sigma, ref_sigma)
    assert torch.equal(cand_idx, ref_idx)

    (ref_xq * up).sum().add(ref_loss).backward()
    (cand_xq * up).sum().add(cand_loss).backward()
    assert_close("stack.input.grad", cand_x.grad, ref_x.grad, atol=STACK_ATOL)
    for level, (layer, ref_book) in enumerate(zip(rq.vq_layers, ref_books)):
        del ref_book
        ref_book_grad = ref_rq.vq_layers[level].embedding.weight.grad
        assert_close(f"stack.book{level}.grad", layer.embed.weight.grad, ref_book_grad,
                     atol=STACK_ATOL)
        ref_sigma_grad = ref_rq.vq_layers[level].auto_sigma_module.sigma.grad
        assert_close(f"stack.sigma{level}.grad",
                     layer.auto_sigma_module.sigma.grad, ref_sigma_grad,
                     atol=STACK_ATOL)


def test_eval_indices_are_repeatable_and_in_range():
    torch.manual_seed(31)
    rq = RQLayer(quantizer_config(8, 16), distance=build_distance())
    rq.eval()
    x = torch.randn(5, 8)
    with torch.no_grad():
        first = rq(x)[3]
        second = rq(x)[3]
    assert torch.equal(first, second)
    assert first.shape == (5, 3)
    assert int(first.min()) >= 0 and int(first.max()) < 16


def test_rqvae_real_path_backpropagates_to_sigma_and_codebook():
    torch.manual_seed(41)
    config = SimpleNamespace(
        hidden_sizes=(12, 8),
        codebook_num=3,
        codebook_size=(16, 16, 16),
        codebook_dim=4,
        dropout=0.0,
        beta=0.25,
        vq_type="diger",
        ema_decay=0.99,
        fix_code_embs=False,
        sk_epsilon=0.0,
        sk_iters=0,
    )
    model = RQVAE(config, in_dim=10, distance=build_distance())
    model.train()
    x = torch.randn(9, 10)
    reconstructed, parts, _, tokens = model(x)
    loss, _ = build_loss(config)(reconstructed, x, parts)
    loss = loss + model.uncertainty_loss(loss)
    assert torch.isfinite(loss)
    loss.backward()
    sigma = model.rq.vq_layers[0].auto_sigma_module.sigma
    assert sigma.grad is not None and torch.isfinite(sigma.grad).all()
    assert float(sigma.grad.abs().sum()) > 0
    assert model.rq.vq_layers[0].embed.weight.grad is not None
    assert tokens.shape == (9, 3)
    model.eval()
    with torch.no_grad():
        assert torch.equal(model.get_indices(x), model.get_indices(x))


def test_checkpoint_reload_reproduces_eval_sids():
    torch.manual_seed(51)
    config = SimpleNamespace(
        hidden_sizes=(12, 8),
        codebook_num=3,
        codebook_size=(16, 16, 16),
        codebook_dim=4,
        dropout=0.0,
        beta=0.25,
        vq_type="diger",
        ema_decay=0.99,
        fix_code_embs=False,
        sk_epsilon=0.0,
        sk_iters=0,
    )
    model = RQVAE(config, in_dim=10, distance=build_distance())
    x = torch.randn(7, 10)
    model.eval()
    with torch.no_grad():
        before = model.get_indices(x)
    payload = {"state_dict": model.state_dict()}
    other = RQVAE(config, in_dim=10, distance=build_distance())
    other.load_state_dict(payload["state_dict"])
    other.eval()
    with torch.no_grad():
        after = other.get_indices(x)
    assert torch.equal(before, after)
