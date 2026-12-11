"""Issue #1062: Phase 1 target preserved; only the L1 cost receives a graph bias."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))

import geokernel_v36_recip as GK  # noqa: E402
import v26_l1assign as V  # noqa: E402
from model.layers import VQLayer  # noqa: E402


def _graph():
    rows = [0, 1, 1, 2, 2, 3, 3, 4, 0, 4]
    cols = [1, 0, 2, 1, 3, 2, 4, 3, 4, 0]
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(5, 5))


def _coords():
    return np.asarray([[1.0, 0.0], [0.8, 0.2], [0.0, 1.0], [-0.2, 0.8], [-1.0, 0.0]], dtype=np.float64)


def test_phase1_target_is_frozen_bitwise():
    target = ROOT.joinpath(*GK.TARGET_REL)
    identity = GK.load_identity(ROOT.joinpath(*GK.IDENTITY_REL))
    with np.load(target, allow_pickle=False) as data:
        digest = str(np.asarray(data["content_digest"]).item())
    assert identity["target_digest"] == digest
    assert identity["target_path"] == str(target)


def test_graph_weights_positive_bounded_symmetric_zero_diagonal():
    w = V.edge_weights(_graph(), _coords(), np.ones(5, dtype=bool), gain=0.2, k=1)
    wd = w.toarray()
    assert np.allclose(wd, wd.T)
    assert np.allclose(np.diag(wd), 0.0)
    assert np.all(w.data > 0.0)
    assert np.all(w.data >= np.exp(-0.2) - 1e-12)
    assert np.all(w.data <= np.exp(0.2) + 1e-12)


def test_local_edges_are_exactly_one_and_long_range_edges_active():
    w = V.edge_weights(_graph(), _coords(), np.ones(5, dtype=bool), gain=0.2, k=1)
    local = V.local_edge_mask(_graph(), 1)
    long_mask = (w > 0).astype(np.float64) - local
    assert local.nnz > 0 and long_mask.nnz > 0
    for row, col in zip(*local.nonzero()):
        assert w[row, col] == 1.0
    assert any(w[row, col] != 1.0 for row, col in zip(*long_mask.nonzero()))


def test_g0_wrapper_matches_base_layer_bitwise():
    torch.manual_seed(0)
    base = VQLayer(8, 4)
    base.embed.weight.data.normal_(0, 0.1)
    ctx = torch.zeros(4, 4)
    valid = torch.zeros(4, dtype=torch.bool)
    wrapper = V.L1GraphBiasVQ(base, ctx, valid, strength=0.0)
    V.set_batch_ids(torch.tensor([0, 1, 2, 3]))
    x = torch.randn(4, 4)
    ref = base(x)
    got = wrapper(x)
    assert torch.equal(ref[0], got[0])
    assert torch.equal(ref[1], got[1])
    assert ref[2] == got[2]
    assert torch.equal(ref[3], got[3])


def test_bias_changes_l1_cost_and_assignment():
    torch.manual_seed(1)
    base = VQLayer(8, 4)
    base.embed.weight.data.normal_(0, 0.1)
    ctx = torch.randn(4, 4)
    wrapper = V.L1GraphBiasVQ(base, ctx, torch.ones(4, dtype=torch.bool), strength=0.1)
    V.set_batch_ids(torch.arange(4))
    x = torch.randn(4, 4)
    assert not torch.equal(wrapper._distances(x), base._distances(x))
    bias = wrapper._graph_bias(x)
    assert torch.all(bias <= 0)
    assert not torch.equal(wrapper._distances(x), base._distances(x))


def test_install_g0_does_not_replace_l1_layer():
    class Model:
        def __init__(self):
            self.rq = type("RQ", (), {})()
            self.rq.vq_layers = torch.nn.ModuleList([VQLayer(8, 4), VQLayer(8, 4), VQLayer(8, 4)])
    model = Model()
    before = model.rq.vq_layers[0]
    ident = V.install(model, _graph(), _coords(), np.ones(5, dtype=bool), strength=0.0)
    assert ident["enabled"] is False
    assert model.rq.vq_layers[0] is before


def test_install_changes_only_l1_and_keeps_sinkhorn_layers_identical():
    class Model:
        def __init__(self):
            self.rq = type("RQ", (), {})()
            self.rq.vq_layers = torch.nn.ModuleList([VQLayer(8, 4), VQLayer(8, 4), VQLayer(8, 4)])
    model = Model()
    tail = list(model.rq.vq_layers[1:])
    ident = V.install(model, _graph(), _coords(), np.ones(5, dtype=bool), strength=0.1)
    assert ident["enabled"] is True
    assert isinstance(model.rq.vq_layers[0], V.L1GraphBiasVQ)
    assert model.rq.vq_layers[1] is tail[0]
    assert model.rq.vq_layers[2] is tail[1]
    assert model.rq.vq_layers[0].use_sk is False
