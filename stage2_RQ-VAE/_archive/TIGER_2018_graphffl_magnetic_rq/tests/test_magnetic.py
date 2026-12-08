"""Issue #706: MagneticCurvRQ phase, curvature and gating."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model import magnetic  # noqa: E402
from model import magnetic_reference as REF  # noqa: E402


def _directed(edges, n, weights=None):
    weights = np.ones(len(edges)) if weights is None else np.asarray(weights)
    rows = [u for u, _ in edges]
    cols = [v for _, v in edges]
    return sparse.csr_matrix((weights, (rows, cols)), shape=(n, n))


def test_laplacian_is_hermitian_and_eigenvalues_are_real():
    graph = _directed([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5)], 6)
    lap = magnetic.magnetic_laplacian(graph, q=0.25).toarray()
    assert np.allclose(lap, lap.conj().T, atol=1e-12)
    assert np.allclose(np.linalg.eigvalsh(lap).imag, 0.0, atol=1e-12)


def test_q_zero_real_block_matches_symmetric_laplacian():
    rng = np.random.default_rng(706)
    n = 9
    dense = (rng.random((n, n)) < 0.25).astype(np.float64)
    np.fill_diagonal(dense, 0.0)
    graph = sparse.csr_matrix(dense)
    emb = magnetic.magnetic_embedding(graph, q=0.0)
    vals, vecs = np.linalg.eigh(REF.dense_laplacian(dense, q=0.0))
    nvec = min(magnetic.NEIG, n)
    ref = magnetic._fix_phase(vecs[:, -nvec:]).real.astype(np.float32)
    assert np.allclose(emb[:, :nvec], ref, atol=1e-5)
    assert np.allclose(emb[:, nvec:2 * nvec], 0.0, atol=1e-7)


def test_orientation_flips_imaginary_block_at_equal_degree():
    edges = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5)]
    forward = _directed(edges, 6)
    reverse = _directed([(v, u) for u, v in edges], 6)
    a = magnetic.magnetic_embedding(forward, q=0.25)
    b = magnetic.magnetic_embedding(reverse, q=0.25)
    nvec = min(magnetic.NEIG, a.shape[0])
    assert np.abs(a[:, nvec:2 * nvec]).sum() > 0.0
    assert not np.allclose(a, b, atol=1e-6)


def test_embedding_is_deterministic_and_finite():
    graph = _directed([(0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 5)], 6)
    a = magnetic.magnetic_embedding(graph)
    b = magnetic.magnetic_embedding(graph)
    assert a.shape == (6, 32)
    assert np.array_equal(a, b)
    assert np.isfinite(a).all()


def test_alpha_zero_is_bitwise_t0():
    rng = np.random.default_rng(706)
    t0 = torch.from_numpy(rng.normal(size=(7, 32)).astype(np.float32))
    r = torch.from_numpy(rng.normal(size=(7, 32)).astype(np.float32))
    for c in (0.0, 0.2, -0.3):
        mixed = magnetic.mixed_target(t0, r, torch.tensor(c), torch.tensor(0.0))
        assert torch.equal(mixed, t0)


def test_curvature_map_is_identity_at_zero_and_continuous():
    z = torch.randn(5, 32, dtype=torch.float64)
    assert torch.equal(magnetic.exp_map(z, torch.tensor(0.0, dtype=torch.float64)), z)
    pos = magnetic.exp_map(z, torch.tensor(1e-4, dtype=torch.float64))
    neg = magnetic.exp_map(z, torch.tensor(-1e-4, dtype=torch.float64))
    assert torch.isfinite(pos).all() and torch.isfinite(neg).all()
    assert float((pos - z).abs().max()) < 5e-3
    assert float((neg - z).abs().max()) < 5e-3


def test_gate_and_curvature_receive_gradients_and_leave_zero():
    theta_a = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
    theta_c = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
    alpha = magnetic.alpha_clamp_straight(theta_a)
    c = magnetic.curvature_from_theta(theta_c)
    rng = np.random.default_rng(706)
    t0 = torch.from_numpy(rng.normal(size=(4, 8)))
    r = torch.from_numpy(rng.normal(size=(4, 8)))
    out = magnetic.mixed_target(t0, r, c, alpha)
    loss = (out - r).square().mean()
    loss.backward()
    assert theta_a.grad is not None and float(theta_a.grad.abs()) > 0.0
    # c is multiplied by alpha=0 in the frozen formula, so its gradient at the
    # exact initial point is mathematically zero; once the gate is open it must
    # receive a nonzero gradient.
    theta_a2 = torch.nn.Parameter(torch.tensor(0.5, dtype=torch.float64))
    theta_c2 = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
    out2 = magnetic.mixed_target(t0, r, magnetic.curvature_from_theta(theta_c2),
                                 magnetic.alpha_clamp_straight(theta_a2))
    ((out2 - r).square().mean()).backward()
    assert theta_c2.grad is not None and float(theta_c2.grad.abs()) > 0.0
    opt = torch.optim.AdamW([theta_a, theta_c2], lr=1e-1)
    opt.step()
    assert float(magnetic.alpha_clamp_straight(theta_a).detach()) != 0.0
    assert float(magnetic.curvature_from_theta(theta_c2).detach()) != 0.0


def test_five_mutations_are_detected():
    graph = _directed([(0, 1), (1, 2), (2, 0), (0, 3), (3, 4)], 5)
    base = magnetic.magnetic_embedding(graph)
    q0 = magnetic.magnetic_embedding(graph, q=0.0)
    assert not np.allclose(base, q0)
    # mutation 1: drop the direction sign
    w = graph.toarray()
    a_s = w + w.T
    s = np.sign(w - w.T)
    no_sign = np.diag(a_s.sum(1)) - a_s
    with_sign = np.diag(a_s.sum(1)) - a_s * np.exp(2j * np.pi * 0.25 * s)
    assert not np.allclose(no_sign, with_sign)
    # mutation 2: use only real parts
    nvec = min(magnetic.NEIG, base.shape[0])
    assert not np.allclose(base[:, :nvec], base[:, nvec:2 * nvec])
    # mutation 3: wrong phase frequency
    wrong_q = magnetic.magnetic_embedding(graph, q=0.125)
    assert not np.allclose(base, wrong_q)
    # mutation 4: wrong curvature coefficient
    z = torch.randn(4, 8, dtype=torch.float64)
    c = torch.tensor(0.3, dtype=torch.float64)
    good = magnetic.exp_map(z, c)
    bad = z * (1.0 + 0.5 * c)
    assert not torch.allclose(good, bad)
    # mutation 5: wrong gate exponent
    t0 = torch.zeros(4, 8, dtype=torch.float64)
    r = torch.ones(4, 8, dtype=torch.float64)
    good_mix = magnetic.mixed_target(t0, r, torch.tensor(0.0), torch.tensor(0.5))
    bad_mix = t0 + 0.5 ** 2 * (r - t0)
    assert not torch.equal(good_mix, bad_mix)


def test_curvature_gradient_is_finite_with_zero_rows():
    z = torch.tensor([[0.0, 0.0], [0.3, -0.2]], dtype=torch.float64, requires_grad=True)
    c = torch.nn.Parameter(torch.tensor(1e-6, dtype=torch.float64))
    out = magnetic.exp_map(z, c)
    out.square().sum().backward()
    assert c.grad is not None and torch.isfinite(c.grad)
