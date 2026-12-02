"""Issue #511: zero-curvature equivalence, left cancellation, isolation, stability."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import mobiusq as MQ  # noqa: E402
from curvature import add_c, exp0, log0  # noqa: E402
from model import RQVAE  # noqa: E402
from model.layers import MLP, RQLayer  # noqa: E402


def _cfg(dim=32, size=(16, 16, 16), sk=(0.003, 50)):
    return SimpleNamespace(hidden_sizes=(16, 24), codebook_num=3, codebook_size=size,
                           codebook_dim=dim, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=sk[0], sk_iters=sk[1])


class Plain(nn.Module):
    """The Euclidean stack of graphm3 with the same shapes (reference)."""

    def __init__(self, config, in_dim):
        super().__init__()
        sizes = (in_dim, *config.hidden_sizes, config.codebook_dim)
        self.encoder = MLP(list(sizes))
        self.rq = RQLayer(config)
        self.decoder = MLP(list(sizes[::-1]))

    def forward(self, x):
        encoded = self.encoder(x)
        quantized, loss, _, tokens = self.rq(encoded)
        return self.decoder(quantized), loss, tokens, quantized


def _pair(seed=0, sk=(0.003, 50)):
    torch.manual_seed(seed)
    cfg = _cfg(sk=sk)
    cand = RQVAE(cfg, in_dim=8)
    plain = Plain(cfg, in_dim=8)
    plain.load_state_dict(cand.state_dict())
    return cand, plain, cfg


def test_zero_curvature_forward_and_gradients_equal_graphm3():
    cand, plain, _ = _pair(1, sk=(-1.0, -1))
    x = torch.randn(24, 8)
    c0 = MQ.CurvBank().zero()
    out_c, quant_c, _, tok_c, z_c = cand(x, return_quantized=True, curvatures=c0)
    out_p, quant_p, tok_p, z_p = plain(x)
    assert torch.equal(tok_c, tok_p)
    assert torch.allclose(z_c, z_p, atol=1e-6, rtol=0.0)
    assert torch.allclose(quant_c, quant_p, atol=1e-6, rtol=0.0)
    head = GC.build_readout(32, 8)
    target = torch.randn(24, 8)
    valid = torch.ones(24, dtype=torch.bool)
    loss_c = out_c.square().mean() + quant_c + GC.graph_coordinate_loss(head, z_c, target, valid)
    loss_p = out_p.square().mean() + quant_p + GC.graph_coordinate_loss(head, z_p, target, valid)
    assert abs(float(loss_c) - float(loss_p)) < 1e-6
    loss_c.backward()
    grads_c = {n: p.grad for n, p in cand.named_parameters()}
    loss_p.backward()
    for name, parameter in plain.named_parameters():
        grad = grads_c.get(name)
        assert grad is not None, name
        assert torch.allclose(grad, parameter.grad, atol=1e-6, rtol=0.0), name


def test_zero_curvature_init_codebook_equals_graphm3():
    cand, plain, _ = _pair(2, sk=(-1.0, -1))
    x = torch.randn(96, 8)
    with torch.no_grad():
        cand.init_codebook(x, curvatures=MQ.CurvBank().zero())
        plain.rq.init_codebook(plain.encoder(x), torch.device("cpu"))
    for a, b in zip(cand.rq.vq_layers, plain.rq.vq_layers):
        assert torch.allclose(a.embed.weight, b.embed.weight, atol=1e-5)

def _torch_stack(z, codes, c):
    parts = MQ.split_parts(z)
    first = [MQ.tangent_compress(parts[d], c[d]) for d in range(MQ.PARTS)]
    points = [exp0(first[d], c[d]) for d in range(MQ.PARTS)]
    previous = None
    for level in range(3):
        u = first if level == 0 else [
            log0(add_c(-previous[d], points[d], c[d]), c[d]) for d in range(MQ.PARTS)]
        e_parts = MQ.split_parts(codes[level])
        q = [u[d] + (e_parts[d] - u[d]).detach() for d in range(MQ.PARTS)]
        step = [exp0(MQ.tangent_compress(q[d], c[d]), c[d]) for d in range(MQ.PARTS)]
        previous = step if level == 0 else [
            add_c(previous[d], step[d], c[d]) for d in range(MQ.PARTS)]
    return MQ.join_parts([log0(previous[d], c[d]) for d in range(MQ.PARTS)])


def test_left_cancellation_holds_for_mixed_signed_curvatures():
    torch.manual_seed(3)
    c = torch.tensor([-0.2, 0.0, 0.15, -0.05], dtype=torch.float64)
    z = torch.randn(6, 32, dtype=torch.float64)
    parts = MQ.split_parts(z)
    first = [MQ.tangent_compress(parts[d], c[d]) for d in range(MQ.PARTS)]
    points = [exp0(first[d], c[d]) for d in range(MQ.PARTS)]
    previous = None
    codes = []
    for level in range(3):
        u = first if level == 0 else [
            log0(add_c(-previous[d], points[d], c[d]), c[d]) for d in range(MQ.PARTS)]
        codes.append(MQ.join_parts(u))  # zero quantization error: e_l = u_l
        step = [exp0(MQ.tangent_compress(u[d], c[d]), c[d]) for d in range(MQ.PARTS)]
        previous = step if level == 0 else [
            add_c(previous[d], step[d], c[d]) for d in range(MQ.PARTS)]
    z_hat = MQ.join_parts([log0(previous[d], c[d]) for d in range(MQ.PARTS)])
    expected = MQ.join_parts(first)
    assert torch.allclose(z_hat, expected, atol=1e-6, rtol=0.0)


def test_bound_and_heavy_tail_stability():
    torch.manual_seed(4)
    for curvature in (-0.25, -0.1, 0.0, 0.1, 0.25):
        c = torch.tensor(curvature)
        heavy = torch.randn(64, 8) * 12.5  # norms up to ~100
        compressed = MQ.tangent_compress(heavy, c)
        if curvature != 0.0:
            assert float(compressed.norm(dim=-1).max()) * (abs(curvature) ** 0.5) < 0.913
    cfg = _cfg(sk=(-1.0, -1))
    model = RQVAE(cfg, in_dim=8)
    bank = MQ.CurvBank()
    with torch.no_grad():
        z = torch.randn(20, 8)
        z[0] *= 100.0 / float(z[0].norm())
        z[1] = z[2]
    c = bank.curvatures()
    with torch.no_grad():
        bank.alpha.copy_(torch.tensor([1.0, -1.0, 0.5, -0.5]))
    c = bank.curvatures()
    recon, quant, _, _, zhat = model(z, return_quantized=True, curvatures=c)
    loss = recon.square().mean() + quant + zhat.square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    for parameter in list(model.parameters()) + list(bank.parameters()):
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()


def test_quant_loss_never_drives_the_curvature():
    torch.manual_seed(5)
    model = RQVAE(_cfg(sk=(-1.0, -1)), in_dim=8)
    bank = MQ.CurvBank()
    with torch.no_grad():
        bank.alpha.copy_(torch.tensor([0.7, -0.4, 0.2, -0.9]))
    x = torch.randn(32, 8)
    _, quant, _, _ = model(x, curvatures=bank.curvatures())
    quant.backward()
    assert bank.alpha.grad is None or float(bank.alpha.grad.abs().sum()) == 0.0
    encoder = [p for n, p in model.named_parameters() if n.startswith("encoder.") and p.grad is not None]
    assert encoder and any(float(p.grad.abs().sum()) > 0.0 for p in encoder)
    embeds = [layer.embed.weight.grad for layer in model.rq.vq_layers]
    assert all(g is not None and bool(torch.isfinite(g).all()) for g in embeds)


def test_all_four_curvatures_receive_nonzero_gradients_at_zero():
    torch.manual_seed(6)
    model = RQVAE(_cfg(sk=(-1.0, -1)), in_dim=8)
    head = GC.build_readout(32, 8)
    bank = MQ.CurvBank()
    x = torch.randn(32, 8)
    recon, quant, _, _, zhat = model(x, return_quantized=True, curvatures=bank.curvatures())
    graph = GC.graph_coordinate_loss(head, zhat, torch.randn(32, 8),
                                     torch.ones(32, dtype=torch.bool))
    loss = recon.square().mean() + quant + graph
    loss.backward()
    grad = bank.alpha.grad
    assert grad is not None and bool(torch.isfinite(grad).all())
    for index, value in enumerate(grad.tolist()):
        assert abs(value) > 0.0, index


def _mobius_residuals(z, codes, alpha):
    """The L2/L3 Möbius residuals of the recurrence for a fixed code triplet."""
    c = 0.25 * torch.tanh(alpha)
    first = MQ.tangent_compress(z, c)
    point = exp0(first, c)
    a1 = exp0(MQ.tangent_compress(first + (codes[0] - first).detach(), c), c)
    u2 = log0(add_c(-a1, point, c), c)
    a2 = add_c(a1, exp0(MQ.tangent_compress(u2 + (codes[1] - u2).detach(), c), c), c)
    u3 = log0(add_c(-a2, point, c), c)
    return u2, u3


def test_curvature_moves_towards_the_sign_of_a_synthetic_mobius_target():
    torch.manual_seed(7)
    z = torch.randn(12, 8, dtype=torch.float64)
    codes = [torch.randn(12, 8, dtype=torch.float64) for _ in range(3)]
    for target_alpha, direction in ((-1.0, -1.0), (0.7, 1.0)):
        with torch.no_grad():
            target = _mobius_residuals(z, codes, torch.tensor(target_alpha, dtype=torch.float64))
        alpha = torch.zeros((), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([alpha], lr=0.05)
        for _ in range(400):
            u2, u3 = _mobius_residuals(z, codes, alpha)
            value = (u2 - target[0]).square().mean() + (u3 - target[1]).square().mean()
            opt.zero_grad()
            value.backward()
            opt.step()
        assert float(alpha.detach()) * direction > 0.0, (target_alpha, float(alpha.detach()))


def test_train_and_eval_selection_agree_under_mixed_curvature():
    torch.manual_seed(8)
    for sk in ((-1.0, -1), (0.003, 50)):
        model = RQVAE(_cfg(sk=sk), in_dim=8)
        bank = MQ.CurvBank()
        with torch.no_grad():
            bank.alpha.copy_(torch.tensor([0.8, -0.6, 0.3, -1.1]))
        c = bank.curvatures()
        x = torch.randn(16, 8)
        model.train()
        _, _, _, tokens_train, z_train = model(x, return_quantized=True, curvatures=c)
        model.eval()
        with torch.no_grad():
            _, _, _, tokens_eval, z_eval = model(x, return_quantized=True, curvatures=c)
        if sk[0] > 0:
            # The frozen #488 recipe keeps Sinkhorn on the last level in
            # training only; the export path must mirror that mode explicitly.
            export = model.get_indices(x, infer_use_sk=True, curvatures=c)
            assert torch.equal(export, tokens_train)
            assert not torch.equal(tokens_train, tokens_eval)
        else:
            assert torch.equal(tokens_train, tokens_eval)
            assert torch.allclose(z_train, z_eval, atol=1e-6, rtol=0.0)
            export = model.get_indices(x, infer_use_sk=False, curvatures=c)
            assert torch.equal(export, tokens_train)


def test_curvature_graph_must_be_rebuilt_for_every_batch():
    """Regression for the epoch-501 crash: one shared c tensor cannot be
    backwarded twice; the trainer must rebuild it inside the batch loop."""
    torch.manual_seed(9)
    model = RQVAE(_cfg(sk=(-1.0, -1)), in_dim=8)
    bank = MQ.CurvBank()
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(bank.parameters()), lr=1e-3)
    x1, x2 = torch.randn(16, 8), torch.randn(16, 8)
    shared = bank.curvatures()
    with pytest.raises(RuntimeError):
        for x in (x1, x2):
            loss = model(x, curvatures=shared)[0].square().mean()
            optimizer.zero_grad()
            loss.backward()
    for x in (x1, x2):
        loss = model(x, curvatures=bank.curvatures())[0].square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert bank.alpha.grad is not None and bool(torch.isfinite(bank.alpha.grad).all())
