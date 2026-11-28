"""Issue #289 R01: the per-module scaled straight-through behavioural routing.

The invariant: the forward value is the real hard selected L1 codeword (bit-exact), while the
distance-ranking loss reaches the L1 codebook with ``beta_c`` and the encoder with ``beta_e`` of the
same loss gradient.  These are the tests the routing mutations must break.
"""
import torch
import pytest

from pair_rank_loss import LEVEL, pair_ranking_loss, scaled_ste_q

# A margin large enough that the hinge is active for any random unit-scale pair: the routing
# test must differentiate a non-zero loss, otherwise every gradient is 0 and the ratio is 0/0.
MARGIN = 10.0


def _rows():
    pos_b = torch.tensor([0])
    pos_c = torch.tensor([1])
    neg_d = torch.tensor([2])
    neg_e = torch.tensor([3])
    return pos_b, pos_c, neg_d, neg_e


def test_the_forward_is_bit_exact_to_the_hard_codeword():
    torch.manual_seed(0)
    c1 = torch.randn(6, 4, dtype=torch.float64, requires_grad=True)
    z = torch.randn(6, 4, dtype=torch.float64, requires_grad=True)
    q = scaled_ste_q(c1, z, 3.7e-6, 2.0e-4)
    assert torch.equal(q, c1.detach()), "the forward is not the real hard codeword"
    assert q.dtype == c1.dtype


def test_the_routing_is_exactly_the_two_scaled_paths():
    torch.manual_seed(7)
    c1 = torch.randn(6, 4, dtype=torch.float64, requires_grad=True)
    z = torch.randn(6, 4, dtype=torch.float64, requires_grad=True)
    beta_c, beta_e = 3.7e-6, 2.1e-4
    pos_b, pos_c, neg_d, neg_e = _rows()
    q = scaled_ste_q(c1, z, beta_c, beta_e)
    loss = pair_ranking_loss(q, pos_b, pos_c, neg_d, neg_e, MARGIN)
    loss.backward()
    q_base = q.detach().clone().requires_grad_(True)
    base_loss = pair_ranking_loss(q_base, pos_b, pos_c, neg_d, neg_e, MARGIN)
    base_grad = torch.autograd.grad(base_loss, q_base)[0]
    assert torch.allclose(c1.grad, beta_c * base_grad, atol=1e-15), "the codebook path scale is wrong"
    assert torch.allclose(z.grad, beta_e * base_grad, atol=1e-15), "the encoder path scale is wrong"
    assert not torch.allclose(c1.grad, z.grad), "the two modules share one scale, not their own budgets"


def test_the_encoder_gradient_is_not_negligible_next_to_the_codebook():
    """The #287 R3 audit: the encoder received 0.0185 % of its own recon budget; the wiring here
    must give it its own beta_e (an order 100x larger path than the codebook's tiny beta_c)."""
    torch.manual_seed(11)
    c1 = torch.randn(6, 4, dtype=torch.float64, requires_grad=True)
    z = torch.randn(6, 4, dtype=torch.float64, requires_grad=True)
    beta_c, beta_e = 2.2e-6, 2.18e-4
    pos_b, pos_c, neg_d, neg_e = _rows()
    q = scaled_ste_q(c1, z, beta_c, beta_e)
    pair_ranking_loss(q, pos_b, pos_c, neg_d, neg_e, MARGIN).backward()
    q_base = q.detach().clone().requires_grad_(True)
    base_grad = torch.autograd.grad(
        pair_ranking_loss(q_base, pos_b, pos_c, neg_d, neg_e, MARGIN), q_base)[0]
    active = base_grad != 0  # the pair members only: the other rows carry no gradient
    enc_ratio = float((z.grad[active] / base_grad[active]).mean())
    cb_ratio = float((c1.grad[active] / base_grad[active]).mean())
    assert enc_ratio == pytest.approx(beta_e, rel=1e-12), "the encoder path does not carry beta_e"
    assert cb_ratio == pytest.approx(beta_c, rel=1e-12), "the codebook path does not carry beta_c"
    assert enc_ratio / cb_ratio > 50.0, "the encoder path is starved relative to the codebook"


def test_bad_scales_are_rejected():
    c1 = torch.zeros(2, 3)
    z = torch.zeros(2, 3)
    with pytest.raises(ValueError):
        scaled_ste_q(c1, z, 0.0, 1.0)
    with pytest.raises(ValueError):
        scaled_ste_q(c1, z, 1.0, float("nan"))
    with pytest.raises(ValueError):
        scaled_ste_q(c1, torch.zeros(2, 4), 1.0, 1.0)
