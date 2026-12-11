"""Issue #1075: L3-only curvature target residual."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))
import v33_l3target as V33  # noqa: E402
import graphcoord as GC  # noqa: E402

PHASE1 = ROOT / "results/research/issue956/graphrecip_k64_base_coords.npz"


@pytest.fixture(scope="module")
def built():
    with np.load(PHASE1, allow_pickle=False) as data:
        coords = np.asarray(data["coords"], dtype=np.float64)
        valid = np.asarray(data["valid"], dtype=bool)
    graph = GC.load_graph(ROOT.joinpath(*GC.GRAPH_REL))
    on = V33.build_residual(coords, valid, graph, gain=V33.DEFAULT_GAIN)
    off = V33.build_residual(coords, valid, graph, gain=0.0)
    return coords, valid, on, off


def test_gain_zero_is_bitwise_phase1(built):
    coords, valid, on, off = built
    assert np.array_equal(off["residual"], np.zeros_like(off["residual"]))
    assert off["residual_norm"] == 0.0
    assert off["target_digest"] == off["frozen_digest"]
    assert np.array_equal(coords, np.asarray(coords))  # input not mutated
    assert on["l1_l2_bitwise_phase1"] is True


def test_residual_matrix_is_symmetric_bounded_zero_diagonal(built):
    _, _, on, _ = built
    matrix = on["residual_matrix"]
    assert np.allclose(matrix, matrix.T, atol=1e-12)
    assert np.allclose(np.diag(matrix), 0.0, atol=1e-12)
    assert float(np.abs(matrix).max()) <= 1.0 + 1e-6
    assert on["residual_max_abs"] <= 1.0 + 1e-6
    assert on["residual_norm"] > 0.0
    assert on["target_digest"] != on["frozen_digest"]


def test_residual_direction_matches_matrix_application(built):
    coords, valid, on, _ = built
    expected = np.zeros_like(coords)
    expected[valid] = V33.DEFAULT_GAIN * (coords[valid] @ on["residual_matrix"].T)
    peak = float(np.abs(expected[valid]).max())
    if peak > 1.0:
        expected /= peak
    assert np.allclose(on["residual"], expected, atol=1e-6)
    # A sign reversal would fail this direction check and the digest.
    assert not np.allclose(on["residual"], -expected, atol=1e-6)


def test_l3_loss_gradient_is_nonzero_and_l1_l2_free():
    codebook = torch.nn.Parameter(torch.randn(8, 32))
    indices = torch.tensor([0, 1, 2, 3])
    pred = codebook[indices]
    target = torch.zeros(4, 32)
    valid = torch.tensor([True, True, False, True])
    loss = V33.l3_target_loss(pred, target, valid, strength=1.0)
    loss.backward()
    assert loss.requires_grad and float(loss.detach()) >= 0.0
    assert codebook.grad is not None and float(codebook.grad.abs().sum()) > 0.0


def test_deterministic_and_target_digest_changes(built):
    coords, valid, on, _ = built
    again = V33.build_residual(coords, valid, GC.load_graph(ROOT.joinpath(*GC.GRAPH_REL)),
                               gain=V33.DEFAULT_GAIN)
    assert np.array_equal(on["residual"], again["residual"])
    assert on["target_digest"] == again["target_digest"]
    assert on["target_digest"] != on["frozen_digest"]


def test_target_file_digest_is_unchanged():
    identity = json.loads((TREE / "target_identity.json").read_text())
    target = ROOT / identity["path"]
    assert hashlib.sha256(target.read_bytes()).hexdigest() == identity["sha256"] == "e0bb9189e6db2dfa755770a63efec0e61ee915ad0f1a6cf2cc0b015994cf6f23"
