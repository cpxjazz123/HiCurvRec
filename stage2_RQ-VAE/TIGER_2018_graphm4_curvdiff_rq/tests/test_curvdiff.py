"""Issue #550: gradient-correct constant-curvature wedge embedding."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

torch.set_num_threads(1)

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import curvdiff as CV  # noqa: E402
import curvdiff_reference as REF  # noqa: E402
import graphm4 as GM4  # noqa: E402


def _y(rng, n=16, scale=0.2):
    return rng.normal(size=(n, 32)) * scale


def test_gradcheck_block_distance_all_curvature_branches():
    torch.manual_seed(0)
    yu = torch.randn(2, 8, dtype=torch.float64, requires_grad=True) * 0.2
    yv = torch.randn(2, 8, dtype=torch.float64, requires_grad=True) * 0.2
    for value in (-0.3, 0.0, 1e-6, -1e-6, 0.3):
        c = torch.tensor(value, dtype=torch.float64, requires_grad=True)
        scale = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda a, b, cc, ss: CV.block_distance(a, b, cc, ss),
            (yu, yv, c, scale), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_gradcheck_full_loss_with_dynamic_scales():
    torch.manual_seed(1)
    Y = torch.randn(6, 32, dtype=torch.float64, requires_grad=True) * 0.2
    vid = torch.arange(6)
    u = torch.tensor([0, 1, 2])
    v = torch.tensor([3, 4, 5])
    dd = torch.tensor([0.5, 0.7, 0.9], dtype=torch.float64)
    alpha = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    log_gamma = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)

    def loss(Y, alpha, log_gamma):
        scales = CV.dynamic_scales(Y, vid)
        D = CV.manifold_distance(Y[u], Y[v], CV.curvature(alpha), scales)
        return CV.distortion(D, dd, log_gamma)

    assert torch.autograd.gradcheck(loss, (Y, alpha, log_gamma),
                                    eps=1e-6, atol=1e-5, rtol=1e-4)


def test_general_two_point_continuity_at_the_zero_band():
    rng = np.random.default_rng(2)
    a = torch.tensor(rng.normal(size=(24, 8)) * 0.2)
    b = torch.tensor(rng.normal(size=(24, 8)) * 0.2)
    base = CV.block_distance(a, b, torch.tensor(0.0, dtype=torch.float64),
                             torch.tensor(1.0, dtype=torch.float64))
    for value in (1e-5 - 1e-9, 1e-5 + 1e-9, -1e-5 - 1e-9, -1e-5 + 1e-9):
        got = CV.block_distance(a, b, torch.tensor(value, dtype=torch.float64),
                                torch.tensor(1.0, dtype=torch.float64))
        assert float((got - base).abs().max()) < 1e-4, value


def test_zero_curvature_is_euclidean():
    rng = np.random.default_rng(3)
    a = _y(rng)
    b = a + rng.normal(size=a.shape) * 0.1
    scales = torch.ones(4, dtype=torch.float64)
    D = CV.manifold_distance(torch.tensor(a), torch.tensor(b),
                             torch.zeros(4, dtype=torch.float64), scales).numpy()
    assert np.allclose(D, np.linalg.norm(a - b, axis=1), rtol=0.0, atol=1e-10)


def test_isotropic_frame_preserves_distortion():
    rng = np.random.default_rng(4)
    Y = rng.normal(size=(64, 32)) * 0.3
    valid = np.ones(64, bool)
    u = rng.integers(0, 64, 400); v = rng.integers(0, 64, 400)
    keep = u != v
    u, v = u[keep], v[keep]
    dd = rng.uniform(0.05, 1.0, len(u))
    scales = np.ones(4)
    c = np.zeros(4)
    train = (u[:320], v[:320], dd[:320], np.zeros(320, bool))
    hu, hv, hd = u[320:], v[320:], dd[320:]
    held = (hu, hv, hd, np.zeros(len(hu), bool))
    g_raw = CV._refit_gamma(Y, c, scales, train, valid, isotropic=False, device="cpu")
    g_iso = CV._refit_gamma(Y, c, scales, train, valid, isotropic=True, device="cpu")
    raw = CV.audit(Y, c, scales, g_raw, held, valid, isotropic=False, device="cpu")
    iso = CV.audit(Y, c, scales, g_iso, held, valid, isotropic=True, device="cpu")
    assert raw["log_distortion"] == pytest.approx(iso["log_distortion"], rel=1e-9, abs=1e-12)
    assert raw["relative_error_mean"] == pytest.approx(iso["relative_error_mean"], rel=1e-9, abs=1e-12)
    coords, mu, sd = CV.isotropic_frame(Y, valid)
    assert np.allclose(sd, sd[0]) and sd[0] > 0
    assert np.allclose(coords, (Y - mu) / sd, atol=1e-12)


def test_origin_identity_and_extremes():
    rng = np.random.default_rng(5)
    v = rng.normal(size=(20, 8))
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    v *= np.linspace(0.001, 0.05, 20)[:, None]
    p = CV.exp_map(torch.tensor(v), torch.tensor(-0.6)).numpy()
    assert np.allclose(REF.distance(p, np.zeros_like(p), -0.6),
                       np.linalg.norm(v, axis=1), rtol=1e-10, atol=1e-12)
    big = torch.tensor(rng.normal(size=(8, 8)) * 1e3)
    pb = CV.exp_map(big, torch.tensor(0.9))
    assert bool(torch.isfinite(pb).all())
    assert float(pb.norm(dim=-1).max()) < math.tan(CV.BETA) / math.sqrt(0.9) + 1e-6


def test_symmetry_triangle_and_reference():
    rng = np.random.default_rng(6)
    a = _y(rng, 32); b = _y(rng, 32); c = _y(rng, 32)
    scales = torch.tensor([1.0, 0.8, 1.1, 0.95], dtype=torch.float64)
    for curvature in ([-0.5] * 4, [0.0] * 4, [0.3] * 4):
        cv = torch.tensor(curvature)
        dab = CV.manifold_distance(torch.tensor(a), torch.tensor(b), cv, scales)
        dba = CV.manifold_distance(torch.tensor(b), torch.tensor(a), cv, scales)
        assert torch.allclose(dab, dba, rtol=1e-12, atol=1e-12)
        dac = CV.manifold_distance(torch.tensor(a), torch.tensor(c), cv, scales)
        dbc = CV.manifold_distance(torch.tensor(b), torch.tensor(c), cv, scales)
        assert bool((dac <= dab + dbc + 1e-9).all())
        ref = REF.manifold_distance(a, b, curvature, np.array([1.0, 0.8, 1.1, 0.95]))
        assert np.allclose(dab.numpy(), ref, rtol=1e-6, atol=1e-9)


def test_same_degree_topology_control():
    from scipy import sparse

    def und(edges, n):
        rows = [u for u, v in edges] + [v for u, v in edges]
        cols = [v for u, v in edges] + [u for u, v in edges]
        return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))

    a = und([(0, 1), (1, 2), (2, 3), (3, 0), (4, 5)], 6)
    b = und([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)], 6)
    assert sorted(np.asarray(a.sum(axis=1)).ravel().astype(int).tolist()) == \
           sorted(np.asarray(b.sum(axis=1)).ravel().astype(int).tolist())
    assert not np.array_equal(GM4.square_motif_adjacency(a).toarray(),
                              GM4.square_motif_adjacency(b).toarray())


def _mds(D, rank=32):
    n = len(D)
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D ** 2) @ J
    w, v = np.linalg.eigh(B)
    idx = np.argsort(w)[::-1][:rank]
    Y = v[:, idx] * np.sqrt(np.maximum(w[idx], 0))[None, :]
    if Y.shape[1] < 32:
        Y = np.pad(Y, ((0, 0), (0, 32 - Y.shape[1])))
    return Y


def _fit_metric(D, steps=300):
    from collections import deque

    n = len(D)
    Y0 = _mds(D)
    u, v = np.triu_indices(n, 1)
    dd = D[u, v]
    keep = dd > 1e-9
    u, v, dd = u[keep], v[keep], dd[keep]
    perm = np.random.default_rng(0).permutation(len(u))
    nv = len(u) // 5
    va, tr = perm[:nv], perm[nv:]
    valid = np.ones(n, bool)
    c0 = CV.fit_embedding(Y0, u[tr], v[tr], dd[tr], valid, steps=steps,
                          learn_curvature=False, device="cpu")
    ad = CV.fit_embedding(Y0, u[tr], v[tr], dd[tr], valid, steps=steps,
                          learn_curvature=True, device="cpu")
    out = {}
    for name, fit, cvec in (("c0", c0, np.zeros(4)), ("adaptive", ad, ad["c"])):
        g = CV._refit_gamma(fit["Y"], cvec, fit["scales"],
                            (u[tr], v[tr], dd[tr], np.zeros(len(tr), bool)), valid,
                            isotropic=False, device="cpu")
        m = CV.audit(fit["Y"], cvec, fit["scales"], g,
                     (u[va], v[va], dd[va], np.zeros(len(va), bool)), valid,
                     isotropic=False, device="cpu")
        out[name] = (m["log_distortion"], cvec)
    return out


def test_synthetic_tree_learns_negative_curvature():
    n = 31
    edges = [(i, 2 * i + 1) for i in range((n - 1) // 2)] + \
            [(i, 2 * i + 2) for i in range((n - 1) // 2)]
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    D = np.zeros((n, n))
    from collections import deque
    for s in range(n):
        q = deque([s]); seen = {s: 0}
        while q:
            x = q.popleft()
            for y in adj[x]:
                if y not in seen:
                    seen[y] = seen[x] + 1
                    q.append(y)
        for t, d in seen.items():
            D[s, t] = d
    D = D / D[D > 0].mean()
    out = _fit_metric(D)
    assert out["adaptive"][0] < out["c0"][0]
    assert float(np.min(out["adaptive"][1])) < -0.1
    assert float(np.mean(out["adaptive"][1])) < 0.0


def test_synthetic_sphere_learns_positive_curvature():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(24, 3))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    D = np.arccos(np.clip(X @ X.T, -1, 1))
    D = D / D[D > 0].mean()
    out = _fit_metric(D)
    assert out["adaptive"][0] < out["c0"][0]
    assert float(np.max(out["adaptive"][1])) > 0.05
