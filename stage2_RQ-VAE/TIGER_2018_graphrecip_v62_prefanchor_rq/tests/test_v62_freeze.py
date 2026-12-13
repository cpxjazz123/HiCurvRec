"""Issue #1167: frozen L1/L2 wiring, export G1, and target-loss tests (no training)."""
from __future__ import annotations
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import v62_wiring as W  # noqa: E402
import v62_export as X  # noqa: E402
import v62_l3diff as L3  # noqa: E402

HOST = W.PHASE1_CKPT.is_file() and X.PHASE1_SID.is_file()
pytestmark = pytest.mark.skipif(not HOST, reason="Phase-1 host assets are absent")


def _config():
    return SimpleNamespace(hidden_sizes=(512, 256, 128), codebook_dim=32, dropout=0.0,
                            codebook_num=3, codebook_size=(256, 256, 256), beta=0.25,
                            vq_type="vq", ema_decay=0.99, sk_epsilon=0.003, sk_iters=50)


def test_l1_l2_parameters_frozen_and_l3_trainable():
    config = _config()
    phase1 = W.load_phase1(config, 768, torch.device("cpu"))
    model = W.load_trainable(config, 768, torch.device("cpu"))
    assert not any(p.requires_grad for p in phase1.parameters())
    for layer in model.rq.vq_layers[:2]:
        assert not any(p.requires_grad for p in layer.parameters())
    assert any(p.requires_grad for p in model.rq.vq_layers[2].parameters())


def test_forward_keeps_l1_l2_numeric_and_only_l3_has_grad():
    config = _config()
    phase1 = W.load_phase1(config, 768, torch.device("cpu"))
    model = W.load_trainable(config, 768, torch.device("cpu"))
    x = torch.zeros(4, 768)
    out = W.forward_v62(model, phase1, x)
    assert out["tokens"].shape == (4, 3)
    assert out["l1_tokens"].shape == (4,) and out["l2_tokens"].shape == (4,)
    assert not out["q12"].requires_grad
    assert out["q3"].requires_grad
    head = W.build_head(32)
    valid = torch.ones(4, dtype=torch.bool)
    target = torch.zeros(4, 32)
    loss = L3.l3_target_loss(head, W.l3_features(out), target, valid)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None for layer in model.rq.vq_layers[:2] for p in layer.parameters())


def test_export_g1_assertion_accepts_phase1_and_rejects_second_column():
    phase = X._tokens()
    assert X.assert_frozen_l12(phase)["col1_mismatches"] == 0
    bad = phase.copy()
    bad[0, 1] = (bad[0, 1] + 1) % 256
    try:
        X.assert_frozen_l12(bad)
    except RuntimeError as exc:
        assert "col2" in str(exc)
    else:
        raise AssertionError("second-column rewrite was not rejected")


def test_repository_g1_checker_passes_phase1_sid():
    entry = X.run_g1_check(X.PHASE1_SID)
    assert entry["pass"] is True
    assert entry["col1_mismatches"] == 0 and entry["col2_mismatches"] == 0


def test_plain_get_indices_export_is_rejected_on_l2_move():
    """A plain get_indices export with an L2 change must fail the v62 G1 gate."""
    config = _config()
    p1 = W.load_phase1(config, 768, torch.device("cpu"))
    emb = torch.from_numpy(np.load(W._repo_root() / "stage1_GeneEmbedding/output_2018/sentence_t5.npy").astype("float32"))
    tokens = p1.get_indices(emb).cpu().numpy()
    bad = tokens.copy()
    bad[0, 1] = (bad[0, 1] + 1) % 256
    try:
        X.assert_frozen_l12(bad)
    except RuntimeError:
        pass
    else:
        raise AssertionError("plain get_indices L2 rewrite was not rejected")


def test_plain_get_indices_three_column_export_is_rejected_by_anchor_gate():
    config = _config()
    phase1 = W.load_phase1(config, 768, torch.device("cpu"))
    emb = torch.from_numpy(np.load(W._repo_root() / "stage1_GeneEmbedding/output_2018/sentence_t5.npy").astype("float32"))
    plain = phase1.get_indices(emb).cpu().numpy()
    with pytest.raises(ValueError, match="shape"):
        X.assert_anchor_freeze(plain, X._phase1_full(), np.zeros(len(plain), dtype=bool))


def test_zero_flow_complete_four_code_sid_is_bitwise_phase1_for_all_three_paths():
    """eta=0, all kappa=0 and all kappa=c must preserve the full 4-code table."""
    phase = X._phase1_full()[:8].copy()
    anchor = np.zeros(len(phase), dtype=bool)
    anchor[:2] = True
    n = 8
    rows, cols = [], []
    for i in range(n):
        j = (i + 1) % n
        rows += [i, j]
        cols += [j, i]
    graph = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    t0 = np.random.default_rng(31).normal(size=(n, 4))
    edges = L3.forman_orth(graph)["u"].size
    cases = [
        dict(eta=0.0),
        dict(kappa_override=np.zeros(edges)),
        dict(kappa_override=np.full(edges, 0.7)),
    ]
    for kwargs in cases:
        result = L3.build_target(graph, t0, **kwargs)
        assert result["zero_flow"] is True
        assert np.array_equal(result["T_v62"], t0)
        raw = X.zero_flow_tokens(result, t0, phase[:, :3], anchor)
        full = X.extend_anchor_collisions(raw, phase, anchor, [256, 256, 256])
        assert np.array_equal(full, phase)


def test_zero_flow_full_sid_reproduces_phase1():
    """With T0 and no training, the complete 4-column SID equals Phase 1."""
    import scipy.sparse as sp
    config = _config()
    p1 = W.load_phase1(config, 768, torch.device("cpu"))
    emb = torch.from_numpy(np.load(W._repo_root() / "stage1_GeneEmbedding/output_2018/sentence_t5.npy").astype("float32"))
    tokens = W.encode_tokens(p1, p1, emb).cpu().numpy()
    ref3 = np.asarray(X._tokens(), dtype=np.int64)
    assert np.array_equal(tokens, ref3)
    n = len(tokens)
    t0 = np.asarray(tokens, dtype=np.float64)
    result = L3.build_target(sp.csr_matrix((n, n)), t0, eta=0.0)
    anchor = np.zeros(n, dtype=bool)
    assert result["zero_flow"] is True
    full_tokens = X.zero_flow_tokens(result, t0, tokens, anchor)
    full = X.extend_anchor_collisions(full_tokens, X._phase1_full(), anchor, [256, 256, 256])
    assert np.array_equal(full, X._phase1_full())


def test_plain_get_indices_export_is_rejected_by_frozen_prefix_gate():
    config = _config()
    phase1 = W.load_phase1(config, 768, torch.device("cpu"))
    plain = W.load_trainable(config, 768, torch.device("cpu"))
    with torch.no_grad():
        plain.rq.vq_layers[0].get_code_embs().add_(0.5)
    with torch.no_grad():
        tokens = plain.get_indices(torch.randn(4, 768))
    with pytest.raises(RuntimeError):
        X.assert_frozen_l12(tokens, phase_tokens=X._tokens()[:4])


def test_three_zero_flow_paths_keep_full_four_code_table_bitwise():
    """eta=0, all kappa=0, and all kappa=c must all reproduce Phase-1 4-codes."""
    phase1 = np.asarray([
        [0, 0, 0, 768], [0, 0, 1, 769], [1, 1, 1, 770],
        [1, 1, 2, 771], [2, 2, 2, 772], [2, 2, 3, 773],
        [3, 3, 3, 774], [3, 3, 4, 775],
    ], dtype=np.int64)
    import scipy.sparse as sp
    n = len(phase1)
    rows, cols = [], []
    for i in range(n):
        j = (i + 1) % n
        rows += [i, j]
        cols += [j, i]
    graph = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    t0 = np.random.default_rng(29).normal(size=(n, 4))
    edges = L3.forman_orth(graph)["u"].size
    anchor = np.asarray([True, True, False, False, False, False, False, False])
    for kwargs in ({"eta": 0.0},
                   {"kappa_override": np.zeros(edges)},
                   {"kappa_override": np.full(edges, 0.7)}):
        result = L3.build_target(graph, t0, **kwargs)
        assert result["zero_flow"] is True
        assert np.array_equal(result["T_v62"], t0)
        tokens = X.zero_flow_tokens(result, t0, phase1[:, :3], anchor)
        full = X.extend_anchor_collisions(tokens, phase1, anchor, [256, 256, 256])
        assert np.array_equal(full, phase1)

    bad = dict(result)
    bad["T_v62"] = np.asarray(t0, dtype=np.float64).copy()
    bad["T_v62"][~anchor, 0] += 1.0
    with pytest.raises(RuntimeError, match="zero-flow target"):
        X.zero_flow_tokens(bad, t0, phase1[:, :3], anchor)
