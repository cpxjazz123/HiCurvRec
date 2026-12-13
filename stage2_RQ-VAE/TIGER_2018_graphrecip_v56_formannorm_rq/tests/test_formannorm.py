"""Issue #1134: dimensionless Forman curvature with combinatorial heat."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
BASE = ROOT / "stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq"
TARGET = ROOT / "results/research/issue1134/target/motif_recip_formannorm_coords.npz"
IDENTITY = ROOT / "results/research/issue1134/target/target_identity.json"
PHASE1 = ROOT / "results/research/issue956/graphrecip_k64_base_coords.npz"
sys.path.insert(0, str(TREE))

import formannorm as ZM  # noqa: E402
import graphrecip as GR  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _setup():
    graph = GR.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz")
    cal = ZM.edge_curvatures(graph)
    degree = np.asarray(cal["degree"], dtype=np.int64)
    valid = degree > 0
    av = cal["adjacency"][valid][:, valid]
    ncomp, labels = connected_components(av, directed=False)
    l, _ = ZM.combinatorial_laplacian(av)
    with np.load(PHASE1, allow_pickle=False) as phase:
        z = np.asarray(phase["coords"], dtype=np.float64)[valid]
        assert np.array_equal(np.asarray(phase["valid"], dtype=bool), valid)
    full_labels = np.full(cal["adjacency"].shape[0], -1, dtype=np.int64)
    full_labels[np.flatnonzero(valid)] = labels
    return cal, valid, av, ncomp, labels, l, z, full_labels


def test_components_and_beta_range():
    cal, _, _, ncomp, labels, _, _, full_labels = _setup()
    assert ncomp == 235
    assert int(np.bincount(labels).sum()) == 2052
    betas = ZM.component_betas(cal, labels, full_labels, ncomp)
    assert betas.shape == (235,)
    assert np.all(np.isfinite(betas))
    assert np.all(betas >= 0.0) and np.all(betas < 1.0)
    assert int((betas == 0).sum()) == 0
    assert 0.0 < float(betas.min()) < float(betas.max()) < 1.0
    assert abs(float(cal["mean_abs_edge_curvature"]) - 1.0) < 1e-12
    assert abs(float(cal["forman_scale"]) - 3.5939072107322527) < 1e-12
    dyads = [int(c) for c in range(ncomp) if int((labels == c).sum()) == 2]
    assert dyads
    fhat = 2.0 / float(cal["forman_scale"])
    assert all(abs(float(betas[c]) - fhat / (1.0 + fhat)) < 1e-12 for c in dyads)


def test_every_component_heat_is_symmetric_psd_and_finite():
    cal, _, _, ncomp, labels, l, z, _ = _setup()
    t = float(np.exp(-cal["mean_abs_edge_curvature"]))
    for c in range(ncomp):
        idx = np.flatnonzero(labels == c)
        hc, h, values = ZM.component_heat(l[idx][:, idx], z[idx], t)
        assert h.shape == (idx.size, idx.size)
        assert np.allclose(h, h.T, atol=1e-10)
        assert np.all(np.isfinite(h)) and np.all(np.isfinite(values))
        assert np.linalg.eigvalsh(h).min() >= -1e-10
        assert np.allclose(hc, h @ z[idx], atol=1e-11)


def test_zero_mode_projection_and_beta_zero_are_identity():
    cal, valid, av, ncomp, labels, l, z, full_labels = _setup()
    betas = ZM.component_betas(cal, labels, full_labels, ncomp)
    t = float(np.exp(-cal["mean_abs_edge_curvature"]))
    out, blocks = ZM.compose_target(labels, z, av, l, t, betas)
    # beta=0 must be bitwise Phase 1, including the 223 collapsed-dyad components.
    zero_out, _ = ZM.compose_target(labels, z, av, l, t, np.zeros(ncomp))
    assert np.array_equal(zero_out, z)
    # P0 Z' == P0 Z for every component.
    max_err = 0.0
    for c in range(ncomp):
        idx = np.flatnonzero(labels == c)
        p0 = np.ones((idx.size, idx.size), dtype=np.float64) / idx.size
        max_err = max(max_err, float(np.max(np.abs(p0 @ (out[idx] - z[idx])))))
    assert max_err < 1e-10
    assert blocks["zero_mode_projection_error"] < 1e-10


def test_old_uniform_mean_formula_fails_regression():
    """The old (1-beta) mean+beta H formula must not satisfy the new invariant."""
    cal, _, av, ncomp, labels, l, z, full_labels = _setup()
    betas = ZM.component_betas(cal, labels, full_labels, ncomp)
    t = float(np.exp(-cal["mean_abs_edge_curvature"]))
    out, blocks = ZM.compose_target(labels, z, av, l, t, betas)
    old = np.empty_like(out)
    for c in range(ncomp):
        idx = np.flatnonzero(labels == c)
        mu = z[idx].mean(axis=0)
        old[idx] = (1.0 - float(betas[c])) * mu + float(betas[c]) * blocks["h"][idx]
    # The old uniform-mean formula must differ somewhere and violate P0.
    chosen = []
    for c in range(ncomp):
        idx = np.flatnonzero(labels == c)
        d = np.asarray(av[idx][:, idx].sum(axis=1)).ravel().astype(np.float64)
        v = np.sqrt(d) / np.sqrt(float(d.sum()))
        p0 = np.outer(v, v)
        err = float(np.max(np.abs(p0 @ (old[idx] - z[idx]))))
        if err > 1e-10:
            chosen.append((c, err))
    assert chosen
    c, err = max(chosen, key=lambda item: item[1])
    assert err > 1e-10
    assert not np.array_equal(out[labels == c], old[labels == c])


def test_zero_gate_is_bitwise_phase1():
    graph = GR.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz")
    ids = np.asarray(np.load(ROOT / "assets/behavior_graph_2018/item_ids.npy", allow_pickle=False), dtype=np.int64)
    arrays, identity = ZM.build_target(graph, ids, zero_gate=True)
    assert identity["gate"] == "zero_curvature_phase1"
    assert identity["zero_mode_projection_error"] == 0.0
    with np.load(PHASE1, allow_pickle=False) as phase:
        for key in phase.files:
            assert np.array_equal(np.asarray(arrays[key]), np.asarray(phase[key])), key


def test_target_identity_boundaries_and_wiring():
    import train_rqvae as trainer

    identity = json.loads(IDENTITY.read_text())
    assert identity["components"] == 235
    assert 0.0 < identity["beta_min"] < identity["beta_max"] < 1.0
    assert abs(identity["heat_time"] - 0.36787944117144233) < 1e-12
    assert abs(identity["mean_abs_edge_curvature"] - 1.0) < 1e-12
    assert identity["zero_mode_projection_error"] < 1e-10
    assert identity["zero_mode_projection_error_after_standardize"] < 1e-10
    assert identity["zero_mode_anchor"].startswith("P0=11^T/n")
    assert _sha(TARGET) == identity["target_sha256"]
    assert Path(trainer.MOTIF_TARGET) == TARGET
    assert not (TREE / "target_identity.json").exists()
    with np.load(TARGET, allow_pickle=False) as data:
        coords = np.asarray(data["coords"], dtype=np.float64)
        valid = np.asarray(data["valid"]).astype(bool)
        assert coords.shape == (9922, 32)
        assert int(valid.sum()) == 2052
        assert np.linalg.matrix_rank(coords[valid]) == 32
    assert tuple(trainer.CODEBOOK_SIZE) == (256, 256, 256)
    for name in ("model.py", "utils.py", "__init__.py", "layers.py"):
        assert _sha(TREE / "model" / name) == _sha(BASE / "model" / name), name
    assert identity["graph_sha256"] == "21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b"


def test_source_scan_has_no_wk_or_graph_construction():
    text = (TREE / "formannorm.py").read_text()
    for token in ("uniongraph", "geokernel", "edge_weight", "W ⊙ K", "l1_prior", "capacity"):
        assert token not in text, token
    assert "A_ij" not in text


def test_combined_laplacian_zero_mode_one_and_uniform_p0():
    cal, _, av, ncomp, labels, l, _, _ = _setup()
    for c in range(ncomp):
        idx = np.flatnonzero(labels == c)
        lc = l[idx][:, idx].toarray()
        assert np.allclose(lc, lc.T, atol=1e-12)
        assert np.allclose(lc @ np.ones(idx.size), 0.0, atol=1e-10)
        vals = np.linalg.eigvalsh(lc)
        assert vals.min() >= -1e-10
        p0 = ZM._zero_mode_matrix(av[idx][:, idx])
        assert np.allclose(p0, np.ones((idx.size, idx.size)) / idx.size, atol=1e-12)
        hc, h, _ = ZM.component_heat(l[idx][:, idx], np.ones((idx.size, 32)), 1.0)
        assert np.allclose(h @ np.ones(idx.size), np.ones(idx.size), atol=1e-10)
        assert np.allclose(p0 @ h, p0, atol=1e-10)

def test_old_normalized_zero_mode_is_not_used():
    cal, _, av, ncomp, labels, l, z, full_labels = _setup()
    # The old sqrt(d) zero mode must not equal the uniform P0 on a non-regular component.
    for c in range(ncomp):
        idx = np.flatnonzero(labels == c)
        if idx.size < 3:
            continue
        d = np.asarray(av[idx][:, idx].sum(axis=1)).ravel().astype(np.float64)
        v = np.sqrt(d) / np.sqrt(float(d.sum()))
        p0_old = np.outer(v, v)
        p0_new = np.ones((idx.size, idx.size)) / idx.size
        assert not np.allclose(p0_old, p0_new, atol=1e-10)
        break


def _small_graph(n, edges):
    from scipy import sparse
    a = sparse.lil_matrix((n, n), dtype=np.float64)
    for i, j in edges:
        a[i, j] = 1.0; a[j, i] = 1.0
    return a.tocsr()


def _edge_values(cal):
    return {(int(i), int(j)): float(v) for (i, j), v in zip(cal["edges"], cal["edge_curvatures"])}


def test_known_small_graph_forman_values():
    cases = [
        (2, [(0, 1)], 2.0),
        (3, [(0, 1), (1, 2), (0, 2)], 1.0),
        (4, [(0, 1), (1, 2), (2, 3), (3, 0)], 2.0),
        (4, [(i, j) for i in range(4) for j in range(i + 1, 4)], 0.0),
    ]
    for n, edges, expected in cases:
        cal = ZM.edge_curvatures(_small_graph(n, edges))
        raw = {(int(i), int(j)): float(v) for (i, j), v in zip(cal["edges"], cal["forman"])}
        norm = _edge_values(cal)
        assert len(raw) == len(edges) == len(norm)
        assert all(abs(v - expected) < 1e-12 for v in raw.values()), (n, raw)
        scale = float(np.mean(np.abs(np.asarray(cal["forman"])))) if len(edges) else 0.0
        if scale > 0:
            assert all(abs(norm[k] - raw[k] / scale) < 1e-12 for k in raw)
