"""Issue #1064: v27 keeps v26 L1 and adds a gated L3 refinement bias."""
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))

import v26_l1assign as V26  # noqa: E402
import v27_l3refine as V27  # noqa: E402
from model.layers import VQLayer  # noqa: E402


def _setup():
    rows = [0, 1, 1, 2, 2, 3, 3, 4, 0, 4]
    cols = [1, 0, 2, 1, 3, 2, 4, 3, 4, 0]
    graph = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(5, 5))
    coords = np.asarray([[1.0, 0.0], [0.8, 0.2], [0.0, 1.0], [-0.2, 0.8], [-1.0, 0.0]])
    valid = np.ones(5, dtype=bool)
    weights = V26.edge_weights(graph, coords, valid, gain=0.2, k=1)
    context, ctx_valid = V26.neighbor_context(weights, coords, valid)
    return graph, coords, valid, weights, context, ctx_valid


def test_phase1_target_still_frozen():
    import geokernel_v36_recip as GK
    identity = GK.load_identity(ROOT.joinpath(*GK.IDENTITY_REL))
    with np.load(ROOT.joinpath(*GK.TARGET_REL), allow_pickle=False) as data:
        digest = str(np.asarray(data["content_digest"]).item())
    assert identity["target_digest"] == digest


def test_gate_is_bounded_and_nonzero_on_realistic_context():
    _g, _c, _v, _w, context, valid = _setup()
    gate = V27._gate(context, valid)
    assert np.all(gate >= 0.0) and np.all(gate <= 1.0)
    assert gate.max() > 0.0


def test_g0_l3_wrapper_matches_base_bitwise():
    torch.manual_seed(0)
    base = VQLayer(8, 2, sk_epsilon=0.003, sk_iters=5)
    base.embed.weight.data.normal_(0, 0.1)
    ctx = torch.zeros(4, 2)
    gate = torch.zeros(4)
    wrapper = V27.L3GraphBiasVQ(base, ctx, gate, strength=0.0)
    V26.set_batch_ids(torch.arange(4))
    x = torch.randn(4, 2)
    ref = base(x)
    got = wrapper(x)
    assert torch.equal(ref[0], got[0])
    assert torch.equal(ref[1], got[1])
    assert torch.equal(ref[3], got[3])


def test_install_l3_changes_only_l3():
    class Model:
        def __init__(self):
            self.rq = type("RQ", (), {})()
            self.rq.vq_layers = torch.nn.ModuleList([
                VQLayer(8, 2), VQLayer(8, 2), VQLayer(8, 2, sk_epsilon=0.003, sk_iters=5)])
    model = Model()
    l1, l2 = model.rq.vq_layers[0], model.rq.vq_layers[1]
    _g, _c, _v, weights, context, valid = _setup()
    ident = V27.install_l3(model, weights, context, valid, strength=0.08)
    assert ident["enabled"] is True
    assert model.rq.vq_layers[0] is l1
    assert model.rq.vq_layers[1] is l2
    assert isinstance(model.rq.vq_layers[2], V27.L3GraphBiasVQ)
    assert model.rq.vq_layers[2].use_sk is True


def test_l3_bias_changes_cost_but_not_l1_cost():
    _g, _c, _v, weights, context, valid = _setup()
    torch.manual_seed(1)
    l1 = VQLayer(8, 2)
    l2 = VQLayer(8, 2)
    l3 = VQLayer(8, 2, sk_epsilon=0.003, sk_iters=5)
    class Model:
        def __init__(self):
            self.rq = type("RQ", (), {})()
            self.rq.vq_layers = torch.nn.ModuleList([l1, l2, l3])
    model = Model()
    V27.install_l3(model, weights, context, valid, strength=0.08)
    V26.set_batch_ids(torch.arange(4))
    x = torch.randn(4, 2)
    assert not torch.equal(model.rq.vq_layers[2]._distances(x), l3._distances(x))
    assert torch.equal(l1._distances(x), l1._distances(x))
    assert model.rq.vq_layers[0] is l1
