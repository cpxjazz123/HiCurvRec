"""Issue #522: Forman-Ricci target invariants and tamper rejection."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import ricci as RC  # noqa: E402


def _adjacency(n, edges):
    rows = [u for u, v in edges] + [v for u, v in edges]
    cols = [v for u, v in edges] + [u for u, v in edges]
    data = np.ones(len(rows), dtype=np.float64)
    return sparse.csr_matrix((data, (rows, cols)), shape=(n, n))


def test_path_and_clique_match_the_augmented_forman_formula():
    path = _adjacency(3, [(0, 1), (1, 2)])
    stat = RC.forman_ricci(path, np.arange(3))
    # Path: F~ = (4-1-2)/3 = 1/3 on both edges, so every node averages 1/3.
    assert np.allclose(stat["kappa_raw"], [1 / 3, 1 / 3, 1 / 3])
    clique = _adjacency(3, [(0, 1), (1, 2), (0, 2)])
    stat = RC.forman_ricci(clique, np.arange(3))
    # Clique: d=2, tri=1, F~ = (4-4+3)/4 = 3/4.
    assert np.allclose(stat["kappa_raw"], [0.75, 0.75, 0.75])


def test_cycle_curvature_is_zero_and_isolated_node_is_masked():
    cycle = _adjacency(4, [(0, 1), (1, 2), (2, 3), (3, 0)])
    stat = RC.forman_ricci(cycle, np.arange(4))
    assert np.allclose(stat["kappa_raw"], 0.0)
    graph = _adjacency(3, [(0, 1)])
    stat = RC.forman_ricci(graph, np.arange(3))
    assert stat["kappa_raw"][2] == 0.0
    assert stat["degree"].tolist() == [1, 1, 0]


def test_standardization_is_bounded_and_masks_invalid_nodes():
    kappa = np.array([-2.0, 0.0, 2.0, 5.0], dtype=np.float64)
    valid = np.array([True, True, True, False])
    target, robust = RC.standardize(kappa, valid)
    assert target[3] == 0.0
    assert np.all(np.abs(target) <= 0.25)
    assert robust["median"] == 0.0
    assert target[0] < 0.0 < target[2]


def test_build_arrays_roundtrips_and_rejects_tampering(tmp_path):
    graph = _adjacency(3, [(0, 1), (1, 2)])
    payload = RC.build_arrays(graph, np.arange(3), np.ones(3, dtype=bool),
                              "a" * 64, "b" * 64)
    path = RC.save_target(tmp_path / "target.npz", payload)
    loaded = RC.RicciTarget(path, graph_sha256="a" * 64, motif_sha256="b" * 64)
    assert loaded.kappa.shape == (3,)
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    arrays["kappa_target"][0] += 0.1
    np.savez(path, **arrays)
    with pytest.raises(ValueError):
        RC.RicciTarget(path, graph_sha256="a" * 64, motif_sha256="b" * 64)
    with pytest.raises(ValueError):
        RC.RicciTarget(path, graph_sha256="c" * 64, motif_sha256="b" * 64)
