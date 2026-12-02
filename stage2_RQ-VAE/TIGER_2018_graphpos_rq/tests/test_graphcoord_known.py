"""Known-answer tests for the issue #378 graph-coordinate target."""
from __future__ import annotations

from pathlib import Path
import sys

import hashlib
import numpy as np
import pytest
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphcoord as G  # noqa: E402


def _path_adjacency(edges, n=4):
    rows, cols, data = [], [], []
    for left, right, weight in edges:
        rows.extend((left, right))
        cols.extend((right, left))
        data.extend((weight, weight))
    return sparse.csr_matrix((np.asarray(data, dtype=np.float64),
                              (rows, cols)), shape=(n, n))


def test_diffusion_known_entries_path():
    a = _path_adjacency([(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)])
    s, g, degree = G.diffusion_matrix(a)
    s = s.toarray()
    g = g.toarray()
    assert degree.tolist() == [1.0, 2.0, 2.0, 1.0]
    assert s[0, 1] == pytest.approx(0.7071067811865476, abs=1e-12)
    assert s[1, 2] == pytest.approx(0.5, abs=1e-12)
    assert g[0, 1] == pytest.approx(0.7071067811865476, abs=1e-12)  # one-step equals S
    assert g[0, 2] == pytest.approx(0.1767766952966369, abs=1e-12)  # 0.5 * S^2
    assert g[0, 3] == pytest.approx(0.0, abs=1e-12)
    assert g[1, 2] == pytest.approx(0.5, abs=1e-12)
    assert g[1, 3] == pytest.approx(0.1767766952966369, abs=1e-12)
    assert np.allclose(np.diag(g), 0.0, atol=0.0)


def test_two_hop_change_moves_g_row_and_keeps_one_step_value():
    base = _path_adjacency([(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)])
    s0, g0, _ = G.diffusion_matrix(base)
    assert g0.toarray()[0, 3] == pytest.approx(0.0, abs=1e-12)
    changed = _path_adjacency([(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (1, 3, 1.0)])
    s1, g1, _ = G.diffusion_matrix(changed)
    # 0-3 is a two-hop connection only after adding 1-3.
    assert g1.toarray()[0, 3] == pytest.approx(0.5 * s1.toarray()[0, 1] * s1.toarray()[1, 3],
                                               abs=1e-12)
    assert g1.toarray()[0, 3] > 0.0
    # The one-step 0-1 value is still the S entry (no two-hop path back to 1).
    assert g1.toarray()[0, 1] == pytest.approx(s1.toarray()[0, 1], abs=1e-12)
    assert not np.allclose(g0.toarray()[0], g1.toarray()[0], atol=1e-6)


def test_diagonal_svd_known_coordinates():
    matrix = np.diag([4.0, 3.0, 2.0, 1.0])
    raw = G.truncated_svd(matrix, rank=2, seed=42)
    assert raw.shape == (4, 2)
    assert raw[0] == pytest.approx([4.0, 0.0], abs=1e-9)
    assert raw[1] == pytest.approx([0.0, 3.0], abs=1e-9)
    assert raw[2] == pytest.approx([0.0, 0.0], abs=1e-9)
    assert raw[3] == pytest.approx([0.0, 0.0], abs=1e-9)


def test_svd_is_deterministic_and_sign_fixed():
    matrix = np.diag([4.0, 3.0, 2.0, 1.0])
    first = G.truncated_svd(matrix, rank=2, seed=42)
    second = G.truncated_svd(matrix, rank=2, seed=42)
    assert np.array_equal(first, second)


def test_standardization_and_isolated_rows():
    raw = np.asarray([[2.0, 4.0], [4.0, 8.0], [9.0, 9.0]])
    valid = np.asarray([True, True, False])
    coords, mu, sd = G.standardize(raw, valid)
    assert mu.tolist() == pytest.approx([3.0, 6.0])
    assert sd.tolist() == pytest.approx([1.0, 2.0])
    assert coords[0].tolist() == pytest.approx([-1.0, -1.0])
    assert coords[1].tolist() == pytest.approx([1.0, 1.0])
    assert coords[2].tolist() == [0.0, 0.0]


def test_payload_rows_are_recomputable():
    a = _path_adjacency([(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)])
    payload = G.build_arrays(a, np.arange(4, dtype=np.int64), seed=42, rank=2)
    raw = payload["raw"]
    coords = payload["coords"]
    mu = payload["mu"]
    sd = payload["sd"]
    valid = payload["valid"].astype(bool)
    assert np.allclose(coords[valid], (raw[valid] - mu) / sd, atol=1e-6)
    assert np.all(coords[~valid] == 0.0)
    assert payload["content_digest"]


def test_huber_known_values():
    diff = np.asarray([0.5, 1.0, 1.5])
    values = G.huber_values(diff, delta=1.0)
    assert values.tolist() == pytest.approx([0.125, 0.5, 1.0])
    assert float(values.mean()) == pytest.approx(0.5416666666666666, abs=1e-12)


def test_saved_target_rows_verify_and_digest_stable(tmp_path):
    a = _path_adjacency([(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)])
    payload = G.build_arrays(a, np.arange(4, dtype=np.int64), seed=42, rank=2)
    path = G.save_arrays(tmp_path / "tiny.npz", payload)
    identity = {
        "schema": "genrec.curvature_gain.target_identity/1",
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "content_digest": str(payload["content_digest"]),
        "rule_id": "test.tiny",
    }
    first = G.GraphTarget(path, identity=identity)
    second = G.GraphTarget(path, identity=identity)
    assert first.digest == second.digest == payload["content_digest"]
    assert first.coords.shape == (4, 2)
    assert first.valid.tolist() == [True, True, True, True]
    # Tampering with the stored coordinate is rejected, not repaired.
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    arrays["coords"] = np.array(arrays["coords"])
    arrays["coords"][0, 0] += 1.0
    np.savez(tmp_path / "tampered.npz", **arrays)
    with pytest.raises(ValueError):
        G.GraphTarget(tmp_path / "tampered.npz", identity=identity)


def test_two_products_with_equal_one_hop_are_distinct():
    # 0 and 1 share 2 with equal one-hop weight and have unique extra neighbors.
    # Their target rows must remain different, so truncation did not merge them.
    adj = _path_adjacency([(0, 2, 1.0), (1, 2, 1.0), (0, 3, 1.0), (1, 4, 1.0)], n=5)
    _, g, _ = G.diffusion_matrix(adj)
    g = g.toarray()
    assert g[0, 2] == pytest.approx(g[1, 2], abs=1e-12)
    assert not np.allclose(g[0], g[1], atol=1e-9)
    assert g[0, 3] > 0.0 and g[1, 3] == 0.0
