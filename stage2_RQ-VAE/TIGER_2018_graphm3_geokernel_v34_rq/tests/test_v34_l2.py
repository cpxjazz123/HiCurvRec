"""Issue #950: curvature-gated L2 residual supervision and strict g=0 degeneration."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import train_rqvae as T  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_l2_weight_is_the_frozen_graph_weight_max():
    assert T.L2_WEIGHT == 0.02 == T.GRAPH_WEIGHT_MAX


def test_gate_zero_makes_the_term_exactly_zero_and_the_loss_bitwise_neutral():
    aux = torch.tensor(3.25, dtype=torch.float64)
    term = T.l2_gated_loss(aux, 0.0)
    assert float(term) == 0.0
    loss = torch.tensor(2.5, dtype=torch.float64)
    assert torch.equal(loss + term, loss)
    assert float(T.l2_gated_loss(aux, 0.16092168717454267)) == pytest.approx(0.02 * 0.16092168717454267 * 3.25, rel=0, abs=1e-15)


def test_gate_gradient_is_nonzero():
    gate = torch.tensor(0.16092168717454267, dtype=torch.float64, requires_grad=True)
    aux = torch.tensor(3.25, dtype=torch.float64)
    T.l2_gated_loss(aux, gate).backward()
    assert gate.grad is not None and float(gate.grad.abs()) == pytest.approx(0.02 * 3.25, rel=1e-12)


def test_l2_term_propagates_gradient_to_the_readout():
    aux = torch.tensor(3.25, dtype=torch.float64, requires_grad=True)
    T.l2_gated_loss(aux, 0.16092168717454267).backward()
    assert float(aux.grad) == pytest.approx(0.02 * 0.16092168717454267, rel=1e-12)


def test_quantized_prefix_shapes_and_full_prefix_equals_the_model_output():
    torch.manual_seed(0)
    model = RQVAE(_cfg(), in_dim=8).double()
    x = torch.randn(7, 8, dtype=torch.float64)
    with torch.no_grad():
        prefix2 = T.quantized_prefix(model, x, levels=2)
        prefix1 = T.quantized_prefix(model, x, levels=1)
        full = model(x, return_quantized=True)[4]
    assert prefix2.shape == (7, 8) and prefix1.shape == (7, 8)
    assert not torch.equal(prefix1, prefix2)
    assert torch.allclose(prefix2, full, rtol=0, atol=0) is False
    assert torch.allclose(T.quantized_prefix(model, x, levels=3), full, rtol=0, atol=1e-12)


def test_prefix_levels_are_cumulative_sums():
    torch.manual_seed(1)
    model = RQVAE(_cfg(), in_dim=8).double()
    x = torch.randn(5, 8, dtype=torch.float64)
    with torch.no_grad():
        encoded = model.encoder(x)
        residual = encoded
        manual = torch.zeros_like(encoded)
        for layer in model.rq.vq_layers[:2]:
            quant, _, _, _ = layer(residual)
            residual = residual - quant
            manual = manual + quant
        got = T.quantized_prefix(model, x, levels=2)
    assert torch.allclose(got, manual, rtol=0, atol=0)


def test_gate_zero_target_is_bitwise_the_frozen_build():
    import numpy as np
    from scipy import sparse
    import graphm3 as GM
    import geokernel_v34_m3 as K

    n = 6
    rows = [0, 1, 1, 2, 2, 0, 3, 4, 4, 5, 5, 3]
    cols = [1, 0, 2, 1, 0, 2, 4, 3, 5, 4, 3, 5]
    g = sparse.csr_matrix((np.ones(12), (rows, cols)), shape=(n, n))
    ids = np.arange(n, dtype=np.int64)
    cal = {"item_ids": ids, "curvatures": np.zeros(4), "gain": 0.0}
    got, ident = K.build_target(g, ids, calibration=cal, rank=4)
    plain = GM.build_arrays(g, ids, rank=4)
    for key in ("raw", "coords", "mu", "sd", "valid", "item_ids", "content_digest"):
        assert np.array_equal(np.asarray(got[key]), np.asarray(plain[key])), key
    assert not ident["kernel_active"]
