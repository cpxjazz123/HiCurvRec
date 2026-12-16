"""Issue #1167: L3 diffusion target and frozen-prefix contract tests (no training)."""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.linalg import expm

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))
import v62_l3diff as M  # noqa: E402
import v62_target as T  # noqa: E402

TARGET_PRESENT = T.V62Target.__module__ and Path(T.ROOT.joinpath(*T.TARGET_REL)).is_file()
HAS_FORWARD = (ROOT / "assets/behavior_graph_2018/forward.npz").is_file()
GRAPH_PRESENT = HAS_FORWARD
import graphrecip as GR  # noqa: E402


def _cycle(n: int) -> sp.csr_matrix:
    rows=[]; cols=[]
    for i in range(n):
        j=(i+1)%n
        rows += [i,j]; cols += [j,i]
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n,n))


def test_forman_orth_known_disjoint_k4_k33():
    n=10
    a=np.zeros((n,n),dtype=np.float64)
    for i in range(4):
        for j in range(i+1,4):
            a[i,j]=a[j,i]=1.0
    for i in range(4,7):
        for j in range(7,10):
            a[i,j]=a[j,i]=1.0
    fr=M.forman_orth(sp.csr_matrix(a))
    assert fr["F"].shape==(15,)
    assert np.allclose(np.sort(np.unique(np.round(fr["F_orth"],8))), [-2.4,3.6])
    # Every degree-pair stratum has zero residual mean by construction.
    for sid in np.unique(fr["stratum_ids"]):
        assert abs(float(fr["F_orth"][fr["stratum_ids"]==sid].mean())) < 1e-12


def test_degree_confound_gate_rejects_correlated_weights():
    u=np.array([0,1,2]); v=np.array([1,2,3])
    degree=np.array([0.,1.,2.,3.])
    with pytest.raises(ValueError, match="degree confounding"):
        M.degree_confound(u,v,np.array([1.,2.,3.]),degree)
    # Pearson low but Spearman high must still be rejected (issue #1162 D6).
    u6 = np.arange(5); v6 = u6 + 1
    with pytest.raises(ValueError, match="degree confounding"):
        M.degree_confound(u6, v6, np.array([0., 10., 2., 3., 4.]),
                          np.arange(6, dtype=np.float64))


def test_zero_flow_eta_zero_all_zero_and_constant():
    a=_cycle(12)
    t0=np.random.default_rng(7).normal(size=(12,4))
    edge_count=M.forman_orth(a)["u"].size
    for kappa in (np.zeros(edge_count), np.full(edge_count, 0.7)):
        result=M.build_target(a,t0,kappa_override=kappa)
        assert result["zero_flow"] is True
        assert np.array_equal(result["T_kappa"],t0)
        assert result["T0_sha256"] == result["T_kappa_sha256"]
    result=M.build_target(a,t0,eta=0.0)
    assert result["zero_flow"] is True
    assert np.array_equal(result["T_kappa"],t0)


@pytest.mark.skipif(not HAS_FORWARD, reason="forward graph host asset is absent")
def test_heat_apply_matches_scipy_expm_on_largest_1456_component():
    from scipy.sparse.csgraph import connected_components
    graph = GR.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz")
    a = GR.reciprocal_adjacency(graph)
    _, labels = connected_components(a, directed=False)
    sizes = np.bincount(labels)
    assert int(sizes.max()) == 1456
    idx = np.flatnonzero(labels == int(np.argmax(sizes)))
    sub = a[idx][:, idx].tocoo()
    n = len(idx)
    u = np.asarray(sub.row, dtype=np.int64); v = np.asarray(sub.col, dtype=np.int64)
    # Keep one undirected edge per pair.
    keep = u < v
    l = M._laplacian(n, u[keep], v[keep], np.ones(int(keep.sum())))
    t = M.spectral_time(l)
    x = np.random.default_rng(11).normal(size=(n, 2))
    got = M.heat_apply(l, x, t, lambda_max=1.0 / t)
    dense = l.toarray()
    expected = expm(-t * dense) @ x
    assert np.max(np.abs(got - expected)) <= 1e-10


def test_target_digest_roundtrip_and_zero_flow():
    a=_cycle(8)
    t0=np.random.default_rng(3).normal(size=(8,4))
    edge_count=M.forman_orth(a)["u"].size
    result=M.build_target(a,t0,kappa_override=np.zeros(edge_count))
    payload, identity=T.payload_from_diffusion(result,np.ones(8,dtype=np.uint8),np.arange(8))
    assert identity["zero_flow"] is True
    assert payload["content_digest"].item()==identity["content_digest"]
    assert np.array_equal(payload["coords"],t0.astype(np.float32))


def test_model_files_are_byte_identical_to_baseline():
    baseline=ROOT/"stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq/model"
    for path in sorted((TREE/"model").glob("*.py")):
        twin=baseline/path.name
        assert twin.is_file(), path.name
        assert path.read_bytes()==twin.read_bytes(), path.name


def test_trainer_wiring_uses_v62_target_and_g1():
    source = (TREE / "train_rqvae.py").read_text()
    for token in ("TIGER_2018_graphrecip_v62_prefanchor_rq", "W61.forward_v62",
                  "D61.l3_target_loss", "V62T.V62Target", "VX.assert_frozen_l12",
                  "find_unused_parameters=True"):
        assert token in source, token


@pytest.mark.skipif(not TARGET_PRESENT, reason="v62 target artifact is absent")
def test_built_target_identity_is_consistent_when_present():
    identity_path = ROOT / "results/research/issue1167/target/target_identity.json"
    target_path = ROOT / "results/research/issue1167/target/v62_prefanchor_coords.npz"
    if not identity_path.is_file() or not target_path.is_file():
        pytest.skip("local built target is absent")
    target = T.V62Target(target_path)
    identity = T.load_identity(identity_path)
    assert target.digest == identity["content_digest"]
    assert target.tk_sha == identity["T_v62_sha256"]
    assert target.valid.sum() == identity["valid"]
    assert identity["training"] is False and identity["stage2"] is False


def test_heat_upper_bound_gate_rejects_curvature_above_zero_bound():
    a = _cycle(8)
    u = np.arange(8); v = (u + 1) % 8
    l = M._laplacian(8, u, v, np.ones(8))
    x = np.zeros((8, 2))
    with pytest.raises(ValueError, match="lambda_max"):
        M.heat_apply(l, x, 0.5, lambda_max=2.0,
                     observed_lambda_max=2.1, lambda_max_upper=2.0)


def test_heat_upper_bound_gate_rejects_curvature_overshoot():
    a = _cycle(8)
    n = a.shape[0]
    u = np.arange(n); v = (u + 1) % n
    l = M._laplacian(n, u, v, np.ones(n))
    x = np.ones((n, 1))
    with pytest.raises(ValueError, match="exceeds"):
        M.heat_apply(l, x, 0.5, lambda_max=1.0,
                     observed_lambda_max=2.0, lambda_max_upper=1.0 + 5e-11)
