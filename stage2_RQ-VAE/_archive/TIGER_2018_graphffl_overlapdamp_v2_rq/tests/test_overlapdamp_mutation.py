"""Mutation tests for the FFL OverlapDampedCurvKernelRQ v2 path.

Each test builds a deliberately wrong variant and asserts that the production
rule rejects it by a concrete numerical assertion. Crashes are not used.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import riccikernel_ffl as K


def _ring(n=32):
    rows, cols = [], []
    for i in range(n):
        for d in (1, 2, 3):
            rows.append(i)
            cols.append((i + d) % n)
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def _edges(a):
    rows = np.repeat(np.arange(a.shape[0]), np.diff(a.indptr))
    return rows, np.asarray(a.indices)


def test_sph_coefficient_mutation_changes_the_known_answer():
    d = np.linspace(0.0, 3.0, 31)
    phi = np.zeros_like(d)
    beta = 0.25
    sig = (0.7, 1.1)
    production = K._sph_kernel(d, beta, sig, phi)
    mutant = 1.0 + beta * (
        np.exp(-d * d / (2 * sig[1] ** 2)) + np.exp(-d * d / (2 * sig[0] ** 2))
    )
    assert np.max(np.abs(production - mutant)) > 1e-6
    assert abs(production[0] - (1.0 + beta)) < 1e-12


def test_sph_sign_mutation_breaks_the_lower_bound():
    d = np.linspace(0.1, 2.0, 21)
    phi = np.full_like(d, 0.4)
    beta = 0.3
    sig = (0.5, 1.0)
    production = K._sph_kernel(d, beta, sig, phi)
    mutant = 1.0 - beta * (1.0 - phi) * (
        0.5 * np.exp(-d * d / (2 * sig[1] ** 2))
        + 0.5 * np.exp(-d * d / (2 * sig[0] ** 2))
    )
    assert np.all(production >= 1.0)
    assert np.any(mutant < 1.0)


def test_jaccard_self_loop_mutation_changes_phi():
    a = _ring()
    b = a.copy()
    b.setdiag(1.0)
    b.eliminate_zeros()
    rows, cols = _edges(a)
    production = K._jaccard_phi(b, rows, cols)
    clean = K._jaccard_phi(a, rows, cols)
    bd = (b != 0).astype(np.float64)
    deg = np.asarray(bd.sum(axis=1)).ravel()
    common = np.asarray((bd @ bd)[rows, cols]).ravel()
    mutant = common / (deg[rows] + deg[cols] - common)
    assert np.allclose(production, clean)
    assert np.any(np.abs(mutant - production) > 1e-12)


def test_zero_curvature_self_loop_mutation_is_rejected():
    import graphffl as GF
    a = GF.motif_matrix(_ring())[0]
    restored = K.kernel_adjacency(
        a, np.zeros(4), np.zeros((a.shape[0], 32)), np.ones(4), gain=0.0
    )
    assert (restored != a).nnz == 0
    mutant = a.copy()
    mutant.setdiag(1.0)
    assert (mutant != a).nnz > 0
    assert (mutant - mutant.T).nnz == 0


def test_target_hash_mutation_changes_content_digest():
    import graphffl as GF

    graph = _ring()
    ids = np.arange(graph.shape[0], dtype=np.int64)
    a = GF.motif_matrix(graph)[0]
    production, _ = K._build_arrays_baseline(a, ids, rank=8)
    wrong = dict(production)
    wrong_scalars = {
        "seed": 42,
        "rank": 8,
        "second_order": float(K.SECOND_ORDER),
        "graph_sha256": K.GC.GRAPH_SHA256,
        "train_sha256": GF.TRAIN_SHA256,
        "items_sha256": GF.ITEMS_SHA256,
        "metadata_sha256": GF.METADATA_SHA256,
    }
    # Recompute the digest with the wrong graph identity; the FFL builder must
    # use the forward-graph hash, so the two digests cannot agree.
    wrong["content_digest"] = np.asarray(
        K.GC._digest_arrays({k: production[k] for k in
                             ("raw", "coords", "mu", "sd", "valid", "item_ids")},
                            wrong_scalars)
    )
    assert str(production["content_digest"]) != str(wrong["content_digest"])
    plain = GF.build_arrays(graph, ids, rank=8)
    assert np.array_equal(np.asarray(production["content_digest"]),
                          np.asarray(plain["content_digest"]))
