"""Math tests for MotifGraphSID v4 motif views and masked-view fusion."""
from __future__ import annotations

import itertools
from pathlib import Path
import sys

import numpy as np
import scipy.sparse as sp
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import motifgraphsid as M  # noqa: E402


def _classify_induced(adjacency: np.ndarray, vertices):
    degree = {vertex: 0 for vertex in vertices}
    edges = []
    for left, right in itertools.combinations(vertices, 2):
        if adjacency[left, right]:
            degree[left] += 1
            degree[right] += 1
            edges.append((left, right))
    count = len(edges)
    degrees = sorted(degree.values())
    if count == 3 and degrees == [1, 1, 2, 2]:
        return "P4", edges
    if count == 3 and degrees == [1, 1, 1, 3]:
        return "K1,3", edges
    if count == 4 and degrees == [2, 2, 2, 2]:
        return "C4", edges
    return None, edges


def _brute_motif_weights(adjacency: np.ndarray) -> dict[str, np.ndarray]:
    n = adjacency.shape[0]
    weights = {name: np.zeros((n, n), dtype=np.int64) for name in M.MOTIF_NAMES}
    for vertices in itertools.combinations(range(n), 4):
        name, edges = _classify_induced(adjacency, vertices)
        if name is None:
            continue
        for left, right in edges:
            weights[name][left, right] += 1
            weights[name][right, left] += 1
    return weights


def test_motif_edge_weights_match_exhaustive_enumeration():
    rng = np.random.default_rng(7)
    for n in (4, 5, 6):
        for probability in (0.25, 0.5, 0.7):
            for _ in range(8):
                upper = (rng.random((n, n)) < probability).astype(np.int8)
                adjacency = np.triu(upper, 1)
                adjacency = adjacency + adjacency.T
                got = M.motif_edge_weights(adjacency)
                want = _brute_motif_weights(adjacency)
                for name in M.MOTIF_NAMES:
                    assert np.array_equal(got[name].toarray().astype(np.int64), want[name])


def test_diffusion_operator_is_offdiag_s_plus_half_s_squared_without_row_normalization():
    adjacency = np.zeros((4, 4), dtype=float)
    adjacency[0, 1] = adjacency[1, 0] = 3.0
    adjacency[1, 2] = adjacency[2, 1] = 1.0
    # Node 3 is isolated; row 3 of H must remain zero.
    h = M.motif_diffusion(adjacency, second_order=0.5).toarray()
    degree = adjacency.sum(axis=1)
    inv = np.zeros_like(degree)
    inv[degree > 0] = 1.0 / np.sqrt(degree[degree > 0])
    s = inv[:, None] * adjacency * inv[None, :]
    expected = s + 0.5 * (s @ s)
    np.fill_diagonal(expected, 0.0)
    assert np.allclose(h, expected, atol=1e-12, rtol=0.0)
    assert np.allclose(np.diag(h), 0.0)
    assert np.allclose(h, h.T)
    assert np.all(h[3] == 0.0) and np.all(h[:, 3] == 0.0)
    # Row-normalisation is NOT part of this operator; row sums vary with weighted degree.
    assert not np.allclose(h[:3].sum(axis=1), 1.0)


def test_truncated_view_coordinates_shapes_validity_and_sign_canonicalization():
    n = 40
    rng = np.random.default_rng(3)
    dense = np.zeros((n, n), dtype=float)
    for _ in range(80):
        i, j = rng.choice(n, size=2, replace=False)
        dense[i, j] = dense[j, i] = rng.uniform(0.1, 1.0)
    sparse_op = sp.csr_matrix(dense)
    # Make item 0 isolated to exercise the empty-view mask.
    sparse_op = sparse_op.tolil()
    sparse_op[0, :] = 0
    sparse_op[:, 0] = 0
    coords, valid = M.truncated_view_coordinates(sparse_op.tocsr(), rank=32, seed=42)
    assert coords.shape == (n, 32)
    assert valid.dtype == bool and not valid[0] and valid[1:].all()
    assert np.all(coords[0] == 0.0)
    assert np.isfinite(coords).all()
    for column in range(coords.shape[1]):
        pivot = int(np.argmax(np.abs(coords[:, column])))
        assert coords[pivot, column] >= 0.0


def test_view_fusion_masks_invalid_views_and_returns_zero_when_no_view_is_valid():
    torch.manual_seed(0)
    fusion = M.ViewFusion()
    views = [torch.randn(5, 32) for _ in range(3)]
    valid = [
        torch.tensor([True, True, False, False, True]),
        torch.tensor([False, True, True, False, False]),
        torch.tensor([False, False, True, False, True]),
    ]
    fused, has_any = fusion(views, valid)
    assert fused.shape == (5, 32)
    assert torch.equal(has_any, torch.tensor([True, True, True, False, True]))
    assert torch.all(fused[3] == 0.0)
    # Valid rows have unit-norm fused coordinates under the scale constraint.
    assert torch.allclose(fused[[0, 1, 2, 4]].norm(dim=-1), torch.ones(4), atol=1e-6, rtol=0.0)
    # Row 0 has only view 0: fusion equals the unit-normalized projection.
    expected = fusion.projections[0](torch.nn.functional.normalize(views[0][0:1], dim=-1))[0]
    expected = torch.nn.functional.normalize(expected, dim=-1)
    assert torch.allclose(fused[0], expected, atol=1e-6, rtol=1e-6)
    # Row 4 has views 0 and 2; changing invalid view 1 for row 4 must not matter.
    views2 = [v.clone() for v in views]
    views2[1][4] = 100.0
    fused2, _ = fusion(views2, valid)
    assert torch.allclose(fused[0], fused2[0], atol=1e-6, rtol=1e-6)
    assert torch.allclose(fused[4], fused2[4], atol=1e-6, rtol=1e-6)
    # Changing a valid view must matter.
    views2[0][4] = 100.0
    fused3, _ = fusion(views2, valid)
    assert not torch.allclose(fused[4], fused3[4], atol=1e-6, rtol=1e-6)


def test_view_and_fused_scale_normalization_remove_svd_scale_imbalance():
    torch.manual_seed(4)
    fusion = M.ViewFusion()
    views = [torch.randn(6, 32) for _ in range(3)]
    valid = [torch.ones(6, dtype=torch.bool) for _ in range(3)]
    base, _ = fusion(views, valid)
    # Scaling any valid view by a positive factor must not change its normalized
    # projection or the fused target direction.
    scaled = [views[0] * 1000.0, views[1] * 0.001, views[2]]
    changed, _ = fusion(scaled, valid)
    assert torch.allclose(base, changed, atol=1e-6, rtol=1e-6)
    assert torch.allclose(base.norm(dim=-1), torch.ones(6), atol=1e-6, rtol=0.0)
