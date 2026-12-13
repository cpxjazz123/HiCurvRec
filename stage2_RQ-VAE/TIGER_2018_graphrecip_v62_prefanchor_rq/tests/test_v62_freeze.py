"""Issue #1167: frozen L1/L2 wiring, export G1, and target-loss tests (no training)."""
from __future__ import annotations
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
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


def test_zero_flow_full_sid_reproduces_phase1():
    """With T0 and no training, the complete 3-column SID equals Phase 1."""
    config = _config()
    p1 = W.load_phase1(config, 768, torch.device("cpu"))
    emb = torch.from_numpy(np.load(W._repo_root() / "stage1_GeneEmbedding/output_2018/sentence_t5.npy").astype("float32"))
    tokens = W.encode_tokens(p1, p1, emb).cpu().numpy()
    ref = np.asarray(X._tokens(), dtype=np.int64)
    assert np.array_equal(tokens, ref)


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
