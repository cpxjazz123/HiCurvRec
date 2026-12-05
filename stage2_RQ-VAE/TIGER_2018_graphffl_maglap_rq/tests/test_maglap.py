"""Issue #705: magnetic Laplacian complex-phase embedding."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model import maglap  # noqa: E402
from model import maglap_reference as REF  # noqa: E402


def _directed(edges, n):
    rows = [u for u, v in edges]
    cols = [v for u, v in edges]
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def test_single_directed_edge_has_analytic_magnetic_laplacian():
    graph = _directed([(0, 1)], 2)
    lap = maglap.magnetic_laplacian(graph, q=1).toarray()
    expected = np.asarray([[1.0, -1.0j], [1.0j, 1.0]], dtype=np.complex128)
    assert np.allclose(lap, expected)
    vals = np.linalg.eigvalsh(lap)
    assert np.allclose(vals, [0.0, 2.0], atol=1e-12)


def test_q_zero_is_the_ordinary_symmetric_laplacian():
    graph = _directed([(0, 1), (1, 2), (2, 0)], 3)
    assert np.allclose(
        maglap.magnetic_laplacian(graph, q=0).toarray(),
        REF.dense_laplacian(graph.toarray(), q=0), atol=1e-12)
    ordinary = REF.dense_laplacian(graph.toarray(), q=0)
    b = graph.toarray()
    support = ((b + b.T) > 0).astype(np.float64)
    degree = support.sum(axis=1)
    assert np.allclose(ordinary, np.diag(degree) - support)


def test_phase_changes_the_directed_three_cycle_spectrum():
    graph = _directed([(0, 1), (1, 2), (2, 0)], 3)
    zero = np.sort(REF.dense_eigh(graph.toarray(), q=0)[0])
    phase = np.sort(REF.dense_eigh(graph.toarray(), q=1)[0])
    assert np.allclose(zero, [0.0, 3.0, 3.0], atol=1e-10)
    assert not np.allclose(zero, phase, atol=1e-6)
    assert np.allclose(phase, [2.0 - np.sqrt(3.0), 2.0, 2.0 + np.sqrt(3.0)], atol=1e-10)


def test_embedding_is_deterministic_and_phase_active():
    graph = _directed([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 2)], 6)
    first = maglap.magnetic_embedding(graph, q=1)
    second = maglap.magnetic_embedding(graph, q=1)
    assert first.shape == (6, 32)
    assert np.array_equal(first, second)
    assert np.isfinite(first).all()
    nvec = min(maglap.NEIG, first.shape[0])
    assert np.abs(first[:, nvec:2 * nvec]).sum() > 0.0


def test_sparse_matrix_matches_the_dense_reference():
    rng = np.random.default_rng(705)
    n = 12
    dense = (rng.random((n, n)) < 0.18).astype(np.float64)
    np.fill_diagonal(dense, 0.0)
    graph = sparse.csr_matrix(dense)
    got = maglap.magnetic_laplacian(graph, q=1).toarray()
    expected = REF.dense_laplacian(dense, q=1)
    assert np.allclose(got, expected, atol=1e-12)
    assert np.allclose(got, got.conj().T, atol=1e-12)


def test_phase_fix_makes_each_pivot_real_positive():
    rng = np.random.default_rng(705)
    vecs = rng.normal(size=(9, 4)) + 1j * rng.normal(size=(9, 4))
    fixed = maglap._fix_phase(vecs)
    for column in range(fixed.shape[1]):
        pivot = fixed[int(np.argmax(np.abs(fixed[:, column]))), column]
        assert abs(pivot.imag) < 1e-12
        assert pivot.real > 0.0


def test_magnetic_target_preserves_the_gradient_route():
    import torch
    from model import RQVAE
    import graphcoord as G
    from types import SimpleNamespace

    graph = _directed([(0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 5)], 6)
    raw = maglap.magnetic_embedding(graph)
    coords, _, _ = maglap.standardize(raw, np.ones(6, dtype=bool))

    torch.manual_seed(705)
    cfg = SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                          codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                          ema_decay=0.99, fix_code_embs=False, sk_epsilon=-1.0, sk_iters=-1)
    model = RQVAE(cfg, in_dim=8)
    x = torch.randn(6, 8)
    _, _, _, _, quantized = model(x, return_quantized=True)
    head = G.build_readout(8, G.RANK)
    target = torch.from_numpy(coords)
    loss = G.graph_coordinate_loss(head, quantized, target,
                                   torch.ones(6, dtype=torch.bool))
    loss.backward()
    assert torch.isfinite(loss)
    assert float(head.weight.grad.abs().sum()) > 0.0
    encoder = next(model.encoder.parameters())
    assert encoder.grad is not None and float(encoder.grad.abs().sum()) > 0.0
