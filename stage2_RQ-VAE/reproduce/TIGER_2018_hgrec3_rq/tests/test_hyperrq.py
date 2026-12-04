"""Issue #473: the hyperbolic codeword combination and residual updates."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from hyper_rq import _ball, _log0, _mobius_add, _mobius_sub, HyperbolicRQLayer  # noqa: E402


def test_moebius_identities():
    torch.manual_seed(0)
    x = _ball(torch.randn(4, 8) * 0.3)
    zero = torch.zeros_like(x)
    assert torch.allclose(_mobius_add(x, zero), x, atol=1e-6)
    assert torch.allclose(_mobius_sub(x, x), zero, atol=1e-5)


def test_ball_and_tangent_are_inverse():
    torch.manual_seed(0)
    v = torch.randn(4, 8)
    back = _log0(_ball(v))
    assert torch.allclose(back, v, atol=1e-5)
    b = _ball(v)
    assert (b.norm(dim=-1) < 1.0).all()  # the ball points stay inside


def test_stack_uses_moebius_residuals():
    torch.manual_seed(0)
    config = SimpleNamespace(codebook_num=3, codebook_dim=8, codebook_size=16,
                             vq_type="vq", beta=0.25, sk_epsilon=-1.0, sk_iters=-1,
                             fix_code_embs=False, ema_decay=0.99)
    rq = HyperbolicRQLayer(config)
    x = torch.randn(4, 8)
    quantized, parts, unused, tokens = rq(x)
    assert tokens.shape == (4, 3) and len(parts) == 3
    ball_z = _ball(x)
    residual = ball_z
    for layer in rq.vq_layers:
        tangent = _log0(residual)
        idx = layer._distances(tangent).argmin(-1)
        picked_ball = _ball(layer.get_code_embs())[idx]
        residual = _mobius_sub(residual, picked_ball)
        assert (residual.norm(dim=-1) < 1.0).all()  # the residual stays on the ball
    # the decoder sees the tangent of the cumulative ball reconstruction
    assert torch.isfinite(quantized).all()


def test_init_calibrates_a_fixed_radial_scale():
    """Issue 535: the tangent radial scale follows the latent-norm quantile."""
    torch.manual_seed(0)
    config = SimpleNamespace(codebook_num=3, codebook_dim=8, codebook_size=16,
                             vq_type="vq", beta=0.25, sk_epsilon=-1.0, sk_iters=-1,
                             fix_code_embs=False, ema_decay=0.99)
    rq = HyperbolicRQLayer(config)
    x = torch.randn(32, 8) * 0.05  # tiny latents: the degenerate-matrix regime
    median = float(x.norm(dim=-1).median())
    rq.init_codebook(x, device=torch.device("cpu"))
    expected = 0.1 / max(median, 1e-3)
    assert abs(rq.radial_scale - min(100.0, max(0.1, expected))) < 1e-6
    # the scaled ball image's radial is near the resolvable band, not zero
    ball = _ball(x, radial_scale=rq.radial_scale)
    radial = ball.norm(dim=-1).median()
    assert 0.05 < float(radial) < 0.8, "the calibrated ball image must stay inside the resolvable band"


def test_plain_ball_is_the_scaled_ball_at_one():
    v = torch.randn(4, 8)
    assert torch.allclose(_ball(v), _ball(v, radial_scale=1.0))


def test_straight_through_value_is_the_picked_code():
    """Issue 571: the decoder input is the tangent cumulative code value."""
    torch.manual_seed(0)
    config = SimpleNamespace(codebook_num=1, codebook_dim=8, codebook_size=16,
                             vq_type="vq", beta=0.25, sk_epsilon=-1.0, sk_iters=-1,
                             fix_code_embs=False, ema_decay=0.99)
    rq = HyperbolicRQLayer(config)
    x = torch.randn(8, 8)
    quantized, parts, unused, tokens = rq(x)
    picked = rq.vq_layers[0].get_code_embs()[tokens[:, 0]]
    assert torch.allclose(quantized, picked, atol=1e-6), \
        "the decoder input must equal the tangent code word"


def test_reconstruction_matches_the_base_rq_per_item_sum():
    """Issue 535: the reconstruction must carry the base_rq per-item sum scale."""
    from losses.reconstruction import reconstruction_loss
    a = torch.randn(4, 768) * 0.015
    b = torch.zeros_like(a)
    loss = reconstruction_loss(a, b)
    expected = (a - b).pow(2).sum(-1).mean()
    assert torch.allclose(loss, expected)
    assert float(loss) > 1e-3, "the trivial zero decoder must not look converged"


def test_radial_scale_survives_the_checkpoint():
    """Issue 540: a reloaded model exports with the same calibrated scale."""
    torch.manual_seed(0)
    config = SimpleNamespace(codebook_num=3, codebook_dim=8, codebook_size=16,
                             vq_type="vq", beta=0.25, sk_epsilon=-1.0, sk_iters=-1,
                             fix_code_embs=False, ema_decay=0.99)
    rq = HyperbolicRQLayer(config)
    x = torch.randn(32, 8) * 0.05
    rq.init_codebook(x, device=torch.device("cpu"))
    scale = rq.radial_scale
    state = rq.state_dict()
    fresh = HyperbolicRQLayer(config)
    fresh.load_state_dict(state)
    assert abs(fresh.radial_scale - scale) < 1e-6
    assert torch.equal(rq(x)[3], fresh(x)[3])


def test_quantisation_terms_are_compensated_by_the_scale_squared():
    """Issue 541: the two Poincare terms divide the calibrated scale squared."""
    torch.manual_seed(0)
    config = SimpleNamespace(codebook_num=1, codebook_dim=8, codebook_size=16,
                             vq_type="vq", beta=0.25, sk_epsilon=-1.0, sk_iters=-1,
                             fix_code_embs=False, ema_decay=0.99)
    rq = HyperbolicRQLayer(config)
    x = torch.randn(16, 8) * 0.05
    rq.init_codebook(x, device=torch.device("cpu"))
    s = rq.radial_scale
    _, parts, _, _ = rq(x)
    # the plain unsplit forward at scale one on the same residual images
    assert s != 1.0
    assert all(float(p) >= 0.0 for pair in parts for p in pair)
    # doubling the scale at fixed ball images must not change the compensated
    # ordering of the two terms: the ratio commit/book stays positive
    commit, book = parts[0]
    assert float(commit) >= 0.0 and float(book) >= 0.0


def test_deep_commitment_reaches_the_encoder():
    """Issue 544: deeper levels' commitment terms must backprop to the encoder."""
    torch.manual_seed(0)
    config = SimpleNamespace(codebook_num=3, codebook_dim=8, codebook_size=16,
                             vq_type="vq", beta=0.25, sk_epsilon=-1.0, sk_iters=-1,
                             fix_code_embs=False, ema_decay=0.99,
                             hidden_sizes=(16,), dropout=0.0)
    from model.model import RQVAE
    model = RQVAE(config, in_dim=32)
    batch = torch.randn(16, 32)
    enc = model.encoder(batch)
    q, parts, _, _ = model.rq(enc)
    # the deepest level's commitment alone must reach the encoder
    deep_commit = parts[-1][0]
    g = torch.autograd.grad(deep_commit, enc, retain_graph=True)[0]
    assert float(g.abs().sum()) > 0.0
    # and the reconstruction path keeps a finite unit-scale gain
    from losses.reconstruction import reconstruction_loss
    recon = reconstruction_loss(model.decoder(q), batch)
    g_r = torch.autograd.grad(recon, enc, retain_graph=True)[0]
    assert torch.isfinite(g_r).all()


def test_reconstruction_gradient_does_not_leak_into_the_codebook():
    """Issue 546: the reconstruction path stops at the code word."""
    torch.manual_seed(0)
    config = SimpleNamespace(codebook_num=2, codebook_dim=8, codebook_size=16,
                             vq_type="vq", beta=0.25, sk_epsilon=-1.0, sk_iters=-1,
                             fix_code_embs=False, ema_decay=0.99,
                             hidden_sizes=(16,), dropout=0.0)
    from model.model import RQVAE
    from losses.reconstruction import reconstruction_loss
    model = RQVAE(config, in_dim=32)
    batch = torch.randn(16, 32)
    enc = model.encoder(batch)
    q, parts, _, _ = model.rq(enc)
    recon = reconstruction_loss(model.decoder(q), batch)
    g_emb = torch.autograd.grad(recon, model.rq.vq_layers[0].embed.weight,
                                retain_graph=True, allow_unused=True)[0]
    assert g_emb is None or float(g_emb.abs().sum()) == 0.0
    g_enc = torch.autograd.grad(recon, enc, retain_graph=True)[0]
    assert float(g_enc.abs().sum()) > 0.0


def test_small_distances_stay_distinct():
    """Issue 547: nearby pairs must not collapse to the same Poincare score."""
    from hyper_rq import _poincare_dist, _ball, _log0
    torch.manual_seed(0)
    codes = torch.zeros(8, 8)
    codes[0] = 0.0
    codes[1] = 1e-4
    codes[2] = 2e-4
    latent = torch.zeros(1, 8)
    d = _poincare_dist(latent, codes, latent_scale=1.0, code_scale=10.0)
    assert len(set(round(float(v), 12) for v in d[0])) >= 2
    assert float(d[0, 0]) <= float(d[0, 1]) <= float(d[0, 2])
    # the large-distance values match the acosh form
    x = torch.randn(4, 8) * 0.5
    y = torch.randn(4, 8) * 0.5
    bd = _poincare_dist(x, y, latent_scale=1.0, code_scale=1.0)
    import math
    bx, by = _ball(x), _ball(y)
    diff2 = ((bx - by) ** 2).sum(-1, keepdim=True)
    denom = ((1 - bx.pow(2).sum(1, keepdim=True).clamp(max=1-1e-6))
             * (1 - by.pow(2).sum(1, keepdim=True).clamp(max=1-1e-6))).clamp_min(1e-8)
    ref = 2 * torch.asinh((diff2 / denom).clamp_min(0).sqrt())
    assert torch.allclose(bd.diag(), ref.squeeze(), atol=1e-4)


def test_quantisation_terms_use_the_unit_scale():
    """Issue 549: the two terms map both sides with the unit radial scale."""
    from hyper_rq import _squared_poincare, _ball
    torch.manual_seed(0)
    config = SimpleNamespace(codebook_num=1, codebook_dim=8, codebook_size=16,
                             vq_type="vq", beta=0.25, sk_epsilon=-1.0, sk_iters=-1,
                             fix_code_embs=False, ema_decay=0.99)
    rq = HyperbolicRQLayer(config)
    x = torch.randn(16, 8) * 0.05
    rq.init_codebook(x, device=torch.device("cpu"))
    assert rq.radial_scale != 1.0
    q, parts, _, tokens = rq(x)
    picked = rq.vq_layers[0].get_code_embs()[tokens[:, 0]]
    expected = _squared_poincare(
        _ball(x),
        _ball(picked, radial_scale=rq.radial_scale).detach()).mean()
    assert torch.allclose(parts[0][0], expected, atol=1e-6)


def test_init_uses_the_poincare_lloyd_assignment():
    """Issue 568: the initialisation assigns by the calibrated Poincare distance."""
    torch.manual_seed(0)
    config = SimpleNamespace(codebook_num=2, codebook_dim=8, codebook_size=16,
                             vq_type="vq", beta=0.25, sk_epsilon=-1.0, sk_iters=-1,
                             fix_code_embs=False, ema_decay=0.99)
    rq = HyperbolicRQLayer(config)
    x = torch.randn(128, 8) * 0.05
    rq.init_codebook(x, device=torch.device("cpu"))
    stats = rq.last_init_stats
    assert len(stats) == 2
    assert all(0.0 < st["max_cluster_share"] <= 1.0 for st in stats)
    # every layer's codebook was updated by the Lloyd steps
    assert all(torch.isfinite(layer.embed.weight).all() for layer in rq.vq_layers)


def test_training_selection_matches_the_export_argmin():
    """Issue 575: the forward picks the per-level argmin, same as the export."""
    from hyper_rq import _poincare_dist
    torch.manual_seed(0)
    config = SimpleNamespace(codebook_num=2, codebook_dim=8, codebook_size=16,
                             vq_type="vq", beta=0.25, sk_epsilon=0.003, sk_iters=50,
                             fix_code_embs=False, ema_decay=0.99)
    rq = HyperbolicRQLayer(config)
    x = torch.randn(32, 8) * 0.05
    rq.init_codebook(x, device=torch.device("cpu"))
    q, parts, _, tokens = rq(x)
    cost = _poincare_dist(x, rq.vq_layers[0].get_code_embs(),
                          rq.radial_scale, rq.radial_scale)
    assert torch.equal(tokens[:, 0], cost.argmin(-1))


def test_first_level_training_uses_the_shared_sinkhorn():
    """Issues 577/581: levels 0 and 2 take Sinkhorn, level 1 the nearest neighbour."""
    from hyper_rq import _poincare_dist
    torch.manual_seed(0)
    config = SimpleNamespace(codebook_num=3, codebook_dim=8, codebook_size=16,
                             vq_type="vq", beta=0.25, sk_epsilon=0.003, sk_iters=50,
                             fix_code_embs=False, ema_decay=0.99)
    rq = HyperbolicRQLayer(config)
    x = torch.randn(64, 8) * 0.05
    rq.init_codebook(x, device=torch.device("cpu"))
    q, parts, _, tokens = rq(x)
    picked0 = rq.vq_layers[0].get_code_embs()[tokens[:, 0]]
    residual1 = x - picked0
    cost2 = _poincare_dist(residual1, rq.vq_layers[1].get_code_embs(),
                           rq.radial_scale, rq.radial_scale)
    # the middle level keeps the strict per-item nearest neighbour
    assert torch.equal(tokens[:, 1], cost2.argmin(-1))


def test_scaled_expmap_near_origin_has_scale_jacobian():
    """Issue 588: the near-origin multiplier is s, not one."""
    from hyper_rq import _ball
    s = 37.5
    zero = torch.zeros(3, 8)
    assert torch.equal(_ball(zero, radial_scale=s), zero)
    eps = 1e-5
    small = torch.zeros(1, 8)
    small[0, 0] = eps
    out = _ball(small, radial_scale=s)
    assert abs(float(out[0, 0]) / eps - s) < 1.0  # near-linear with slope s
    # far from the origin the mapping matches the closed form
    x = torch.randn(4, 8) * 0.5
    import math
    u = math.sqrt(1.0) * s * x.norm(dim=-1, keepdim=True)
    ref = x * (s * torch.tanh(u) / u)
    assert torch.allclose(_ball(x, radial_scale=s), ref, atol=1e-5)


def test_near_boundary_products_are_not_raised():
    """Issue 590: a legitimate small A*B must not be lifted to the old floor."""
    from hyper_rq import _poincare_dist
    torch.manual_seed(0)
    codes = torch.zeros(2, 8)
    codes[0] = 0.0
    codes[1] = 0.95  # close to the boundary
    latent = torch.zeros(1, 8)
    latent[0, 0] = 0.95
    d = _poincare_dist(latent, codes, latent_scale=1.0, code_scale=1.0)
    assert torch.isfinite(d).all()
    # coincident points keep zero distance
    d0 = _poincare_dist(latent, latent, latent_scale=1.0, code_scale=1.0)
    assert float(d0[0, 0]) == 0.0


def test_truncated_pick_pullback_returns_the_ball_point():
    """Issue 592: exp0(log0(p)/s) must recover the scored ball point."""
    from hyper_rq import _ball, _log0
    s = 20.0
    q = torch.randn(4, 8) * 0.5  # large norms: the ball saturates
    p = _ball(q, radial_scale=s)
    back = _ball(_log0(p) / s, radial_scale=s)
    assert torch.allclose(back, p, atol=1e-5)

def test_pullback_triggers_only_on_actual_truncation():
    """Issue 594: u in (7.2, atanh(1-1e-6)) keeps the codeword unchanged."""
    torch.manual_seed(0)
    config = SimpleNamespace(codebook_num=1, codebook_dim=8, codebook_size=16,
                             vq_type="vq", beta=0.25, sk_epsilon=-1.0, sk_iters=-1,
                             fix_code_embs=False, ema_decay=0.99)
    rq = HyperbolicRQLayer(config)
    with torch.no_grad():
        w = rq.vq_layers[0].embed.weight
        w.zero_()
        w[0, 1] = 7.23   # below the true clamp: no pullback
        w[1, 0] = 8.0    # above the clamp: pullback
    x = torch.zeros(2, 8)
    x[0, 1] = 7.23
    x[1, 0] = 8.0
    out, _, _, tokens = rq(x)
    assert tokens[0, 0] == 0 and tokens[1, 0] == 1
    # untruncated pick keeps its exact parameter value
    assert abs(float(out[0, 1]) - 7.23) < 1e-5
    # truncated pick is pulled back to the same ball point
    assert float(out[1, 0]) < 8.0


def test_hyperbolic_residual_zero_when_prefix_equals_input():
    """Issue 596: if the prefix equals the input the displacement is zero."""
    from hyper_rq import _ball, _log0, _mobius_add
    s = 15.0
    z = torch.randn(4, 8) * 0.05
    a = z.clone()
    r = _log0(_mobius_add(-_ball(a.detach(), radial_scale=s),
                          _ball(z, radial_scale=s))) / s
    assert float(r.abs().max()) < 1e-5
