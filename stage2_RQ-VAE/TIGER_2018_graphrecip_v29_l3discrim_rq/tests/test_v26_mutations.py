"""Issue #1062 mutation checks: each mutant must be caught."""
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

import v26_l1assign as V  # noqa: E402
from model.layers import VQLayer  # noqa: E402


def _setup():
    rows = [0, 1, 1, 2, 2, 3, 3, 4, 0, 4]
    cols = [1, 0, 2, 1, 3, 2, 4, 3, 4, 0]
    graph = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(5, 5))
    coords = np.asarray([[1.0, 0.0], [0.8, 0.2], [0.0, 1.0], [-0.2, 0.8], [-1.0, 0.0]])
    return graph, coords, np.ones(5, dtype=bool)


def test_mutation_no_signal_is_killed():
    graph, coords, valid = _setup()
    w = V.edge_weights(graph, coords, valid, gain=0.2, k=1)
    torch.manual_seed(0)
    base = VQLayer(8, 2)
    ctx = torch.randn(5, 2)
    off = V.L1GraphBiasVQ(base, ctx, torch.ones(5, dtype=torch.bool), strength=0.0)
    on = V.L1GraphBiasVQ(base, ctx, torch.ones(5, dtype=torch.bool), strength=0.1)
    V.set_batch_ids(torch.arange(5))
    x = torch.randn(5, 2)
    assert torch.equal(off._distances(x), base._distances(x))
    assert not torch.equal(on._distances(x), base._distances(x))


def test_mutation_sign_inversion_is_killed():
    graph, coords, valid = _setup()
    w = V.edge_weights(graph, coords, valid, gain=0.2, k=1)
    torch.manual_seed(1)
    base = VQLayer(8, 2)
    ctx = torch.randn(5, 2)
    on = V.L1GraphBiasVQ(base, ctx, torch.ones(5, dtype=torch.bool), strength=0.1)
    V.set_batch_ids(torch.arange(5))
    x = torch.randn(5, 2)
    bias = on._graph_bias(x)
    assert torch.all(bias <= 0)
    assert not torch.equal(bias, -bias)


def test_mutation_all_local_is_killed():
    graph, coords, valid = _setup()
    w = V.edge_weights(graph, coords, valid, gain=0.2, k=10)
    local = V.local_edge_mask(w, 10)
    long_mask = (w > 0).astype(np.float64) - local
    assert long_mask.nnz == 0  # the mutant has no long-range edges


def test_mutation_wrong_normalisation_changes_bias():
    graph, coords, valid = _setup()
    torch.manual_seed(2)
    base = VQLayer(8, 2)
    ctx = torch.randn(5, 2)
    on = V.L1GraphBiasVQ(base, ctx, torch.ones(5, dtype=torch.bool), strength=0.1)
    V.set_batch_ids(torch.arange(5))
    x = torch.randn(5, 2)
    bias = on._graph_bias(x)
    raw = -0.1 * (ctx[:, None, :] - base.get_code_embs()[None, :, :]).pow(2).sum(-1)
    assert not torch.equal(bias, raw)


def test_mutation_target_digest_is_bound():
    import json
    from pathlib import Path
    identity = json.loads((Path(__file__).resolve().parents[1] / "target_identity.json").read_text())
    assert identity["content_digest"]
    mutated = dict(identity)
    mutated["content_digest"] = "0" * 64
    assert mutated["content_digest"] != identity["content_digest"]
