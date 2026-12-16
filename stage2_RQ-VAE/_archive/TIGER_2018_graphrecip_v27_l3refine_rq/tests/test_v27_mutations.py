"""Issue #1064 mutation checks for the gated L3 signal."""
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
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


def test_mutation_no_l3_signal_is_killed():
    _g, _c, _v, weights, context, valid = _setup()
    torch.manual_seed(0)
    l3 = VQLayer(8, 2, sk_epsilon=0.003, sk_iters=5)
    on = V27.L3GraphBiasVQ(l3, torch.tensor(context, dtype=torch.float32),
                           torch.tensor(V27._gate(context, valid), dtype=torch.float32),
                           strength=0.08)
    V26.set_batch_ids(torch.arange(5))
    x = torch.randn(5, 2)
    assert not torch.equal(on._distances(x), l3._distances(x))


def test_mutation_gate_is_bounded_and_sign_killed():
    _g, _c, _v, _w, context, valid = _setup()
    gate = V27._gate(context, valid)
    assert gate.max() > 0.0
    assert np.all(gate >= 0.0) and np.all(gate <= 1.0)


def test_mutation_normalisation_is_checked():
    _g, _c, _v, _w, context, valid = _setup()
    torch.manual_seed(1)
    l3 = VQLayer(8, 2, sk_epsilon=0.003, sk_iters=5)
    on = V27.L3GraphBiasVQ(l3, torch.tensor(context, dtype=torch.float32),
                           torch.tensor(V27._gate(context, valid), dtype=torch.float32),
                           strength=0.08)
    V26.set_batch_ids(torch.arange(5))
    x = torch.randn(5, 2)
    bias = on._graph_bias(x)
    raw = -0.08 * torch.tensor(V27._gate(context, valid))[:, None] * (
        torch.tensor(context)[:, None, :] - l3.get_code_embs()[None, :, :]).pow(2).sum(-1)
    assert not torch.equal(bias, raw)


def test_mutation_l1_l2_are_not_replaced():
    _g, _c, _v, weights, context, valid = _setup()
    l1, l2, l3 = VQLayer(8, 2), VQLayer(8, 2), VQLayer(8, 2, sk_epsilon=0.003, sk_iters=5)
    class Model:
        def __init__(self):
            self.rq = type("RQ", (), {})()
            self.rq.vq_layers = torch.nn.ModuleList([l1, l2, l3])
    model = Model()
    V27.install_l3(model, weights, context, valid, strength=0.08)
    assert model.rq.vq_layers[0] is l1 and model.rq.vq_layers[1] is l2


def test_mutation_frozen_target_digest_is_bound():
    import json
    import geokernel_v36_recip as GK
    identity = GK.load_identity(TREE.parents[1].joinpath(*GK.IDENTITY_REL))
    assert identity["target_digest"] == "49c1d01c69f3eae544dd35c2f3a0760d9333f1f855856be0674c94fb11ee7130"
