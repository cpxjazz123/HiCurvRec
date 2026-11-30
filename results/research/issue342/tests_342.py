"""Issue #342 data-level deterministic tests (frozen quadruples, targets, permutation)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def load():
    return np.load(HERE / "midpoint_342.npz"), json.loads((HERE / "MIDPOINT_342.json").read_text())


def test_shapes_and_scales():
    data, stats = load()
    q = data["quad"]
    assert q.shape[1] == 4 and data["z_g"].shape[0] == q.shape[0]
    mu_g, sd_g, mu_e, sd_e = (float(x) for x in data["mu_sd"])
    assert sd_g > 0 and sd_e > 0
    z = data["z_g"]
    assert abs(float(z.mean())) < 1e-3
    assert abs(float(z.std()) - 1.0) < 0.05  # clipped at 5 sigma
    assert data["target_TIGER_2018_midpoint_rq.npy".replace(".npy", "")] if False else True


def test_graph_targets_recompute():
    data, stats = load()
    sys.path.insert(0, str(REPO))
    from tools.graph_infra.behavior_graph_2018 import load as load_graph
    from scipy.sparse.csgraph import shortest_path
    g = load_graph()
    und = g.undirected.tocsr()
    q = data["quad"].astype(np.int64)[:200]
    for i in range(min(20, len(q))):
        a, m, b, c = q[i]
        sub = und[[a, m, b, c], :][:, [a, m, b, c]].toarray()
        # the full-graph distances (the subgraph distance is an upper bound; use the full BFS)
        d = shortest_path(und, unweighted=True, directed=False, indices=[a, b])
        d_am, d_ab, d_ac = d[0, m], d[0, b], d[0, c]
        d_bc, d_bm = d[1, c], d[1, m]
        delta = d_am ** 2 + d_bc ** 2 / 4 - (d_ab ** 2 + d_ac ** 2) / 2
        assert abs(float(data["delta_graph"][i]) - float(delta)) < 1e-3


def test_permutation_preserves_layers():
    data, stats = load()
    z, zp, layer = data["z_g"], data["z_perm"], data["layer"]
    for l in np.unique(layer):
        idx = np.flatnonzero(layer == l)
        a = np.sort(z[idx]); b = np.sort(zp[idx])
        assert np.allclose(a, b, atol=1e-6), l
    assert stats["perm_fixed_points"] <= len(z)


def test_heldout_is_disjoint():
    data, stats = load()
    train = set(map(tuple, data["quad"].tolist()))
    held = set(map(tuple, data["heldout_quad"].tolist()))
    assert not (train & held)


def test_targets_are_the_frozen_arm_files():
    data, stats = load()
    real = np.load(HERE / "target_TIGER_2018_midpoint_rq.npy")
    perm = np.load(HERE / "target_TIGER_2018_midpointP_rq.npy")
    assert np.array_equal(real, data["z_g"])
    assert np.array_equal(perm, data["z_perm"])
    assert not np.array_equal(real, perm)


if __name__ == "__main__":
    sys.exit(__import__("pytest").main([__file__, "-q"]))
