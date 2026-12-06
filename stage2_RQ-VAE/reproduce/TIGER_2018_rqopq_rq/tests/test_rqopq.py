"""RQ-OPQ alignment tests: fixed rotation/codebooks, codes, forward and VJP."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(TREE / "tests"))

from opq_reference import reference_forward  # noqa: E402
from distances import build_distance  # noqa: E402
from losses import build_loss, quantization_total  # noqa: E402
from model.model import RQVAE  # noqa: E402
from model.opq import OPQ2Layer, RQOPQ  # noqa: E402

ATOL = 1e-6


def cfg():
    return SimpleNamespace(
        codebook_num=3,
        codebook_dim=32,
        codebook_size=(256, 256, 256),
        beta=0.25,
        vq_type="rqopq",
        ema_decay=0.99,
        fix_code_embs=False,
        sk_epsilon=0.003,
        sk_iters=50,
        hidden_sizes=(12, 8),
        dropout=0.0,
    )


def build_candidate():
    torch.manual_seed(7)
    rq = RQOPQ(cfg(), distance=build_distance())
    R = torch.linalg.qr(torch.randn(32, 32)).Q
    cb0 = torch.randn(256, 32)
    cb1 = torch.randn(256, 16)
    cb2 = torch.randn(256, 16)
    with torch.no_grad():
        rq.opq.R.copy_(R)
        rq.opq.codebooks[0].weight.copy_(cb1)
        rq.opq.codebooks[1].weight.copy_(cb2)
        rq.coarse.embed.weight.copy_(cb0)
    z = torch.randn(9, 32)
    return rq, z, R, cb0, cb1, cb2


def assert_close(name, actual, expected, atol=ATOL):
    if not torch.allclose(actual, expected, atol=atol, rtol=0):
        raise AssertionError(f"{name}: max_abs_error={(actual-expected).abs().max().item():.3e}")


def test_forward_codes_and_parts_match_reference():
    rq, z, R, cb0, cb1, cb2 = build_candidate()
    q, parts, unused, tokens = rq(z)
    ref_q, ref_tokens, ref_parts, _, _, _, _, _, _ = reference_forward(
        z, R, cb0, cb1, cb2, beta=0.25
    )
    assert_close("q_total", q, ref_q)
    assert torch.equal(tokens, ref_tokens)
    assert len(parts) == 3 and len(ref_parts) == 3
    for level, (cand, ref) in enumerate(zip(parts, ref_parts)):
        assert_close(f"commitment{level}", cand[0], ref[0])
        assert_close(f"codebook{level}", cand[1], ref[1])
    err = (rq.opq.R.t() @ rq.opq.R - torch.eye(32)).abs().max().item()
    assert err < 1e-5


def test_gradients_match_reference():
    rq, base_z, R, cb0, cb1, cb2 = build_candidate()
    cand_z = base_z.clone().requires_grad_(True)
    ref_z = base_z.clone().requires_grad_(True)
    ref_R = R.clone().requires_grad_(True)
    ref_cb0 = cb0.clone().requires_grad_(True)
    ref_cb1 = cb1.clone().requires_grad_(True)
    ref_cb2 = cb2.clone().requires_grad_(True)
    with torch.no_grad():
        rq.opq.R.copy_(R)
        rq.opq.codebooks[0].weight.copy_(cb1)
        rq.opq.codebooks[1].weight.copy_(cb2)
        rq.coarse.embed.weight.copy_(cb0)
    up = torch.randn(9, 32)

    q, parts, _, _ = rq(cand_z)
    loss = (q * up).sum() + quantization_total(parts, 0.25)
    loss.backward()
    ref_q, _, ref_parts, _, _, _, _, _, _ = reference_forward(
        ref_z, ref_R, ref_cb0, ref_cb1, ref_cb2, 0.25
    )
    ref_loss = (ref_q * up).sum() + sum(
        k + 0.25 * c for c, k in ref_parts
    ) / 3.0
    ref_loss.backward()

    assert_close("input.grad", cand_z.grad, ref_z.grad)
    assert_close("cb0.grad", rq.coarse.embed.weight.grad, ref_cb0.grad)
    assert_close("R.grad", rq.opq.R.grad, ref_R.grad)
    assert_close("cb1.grad", rq.opq.codebooks[0].weight.grad, ref_cb1.grad)
    assert_close("cb2.grad", rq.opq.codebooks[1].weight.grad, ref_cb2.grad)


def test_subspace_rotation_roundtrip():
    torch.manual_seed(11)
    R = torch.linalg.qr(torch.randn(32, 32)).Q
    layer = OPQ2Layer(distance=build_distance())
    with torch.no_grad():
        layer.R.copy_(R)
    x = torch.randn(5, 32)
    assert_close("rotation roundtrip", layer.inverse(layer.rotate(x)), x, atol=1e-6)


def test_projection_restores_orthogonality():
    torch.manual_seed(12)
    layer = OPQ2Layer(distance=build_distance())
    with torch.no_grad():
        layer.R.add_(0.1 * torch.randn_like(layer.R))
    layer.orthogonalize_()
    err = (layer.R.t() @ layer.R - torch.eye(32)).abs().max().item()
    assert err < 1e-5


def test_rqvae_real_path_and_checkpoint_reload():
    torch.manual_seed(21)
    config = cfg()
    model = RQVAE(config, in_dim=12, distance=build_distance())
    model.train()
    x = torch.randn(10, 12)
    reconstructed, parts, _, tokens = model(x)
    assert tokens.shape == (10, 3)
    assert len(parts) == 3
    loss, _ = build_loss(config)(reconstructed, x, parts)
    loss.backward()
    assert model.rq.opq.R.grad is not None and model.rq.opq.R.grad.abs().sum() > 0
    assert model.rq.opq.codebooks[0].weight.grad is not None
    model.rq.orthogonalize_()
    err = (model.rq.opq.R.t() @ model.rq.opq.R - torch.eye(32)).abs().max().item()
    assert err < 1e-5
    model.eval()
    with torch.no_grad():
        before = model.get_indices(x)
    state = model.state_dict()
    other = RQVAE(config, in_dim=12, distance=build_distance())
    other.load_state_dict(state)
    other.eval()
    with torch.no_grad():
        after = other.get_indices(x)
    assert torch.equal(before, after)


def test_ivf1_center_matches_reference():
    rq, z, R, cb0, cb1, cb2 = build_candidate()
    center = torch.randn(32)
    with torch.no_grad():
        rq.opq.center.copy_(center)
    q, parts, _, tokens = rq(z)
    ref_q, ref_tokens, ref_parts, *_ = reference_forward(
        z, R, cb0, cb1, cb2, 0.25, center=center
    )
    assert_close("center.q_total", q, ref_q)
    assert torch.equal(tokens, ref_tokens)
    for level, (cand, ref) in enumerate(zip(parts, ref_parts)):
        assert_close(f"center.commitment{level}", cand[0], ref[0])
        assert_close(f"center.codebook{level}", cand[1], ref[1])
