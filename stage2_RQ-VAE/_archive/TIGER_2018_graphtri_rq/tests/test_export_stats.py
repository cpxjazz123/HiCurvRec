"""Issue #458: export-time SID statistics must describe the unbiased export."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import train_rqvae as T  # noqa: E402
from model import RQVAE  # noqa: E402


def _model():
    from types import SimpleNamespace
    torch.manual_seed(42)
    cfg = SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                          codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                          ema_decay=0.99, fix_code_embs=False,
                          sk_epsilon=0.003, sk_iters=50)
    return RQVAE(cfg, in_dim=8).eval(), torch.randn(16, 8)


def test_nonzero_bias_changes_tokens_and_clear_restores_export_view():
    model, x = _model()
    with torch.no_grad():
        before = model.get_indices(x)
        model.set_assignment_bias(torch.linspace(-10.0, 10.0, 8))
        biased = model.get_indices(x)
        model.clear_assignment_bias()
        after = model.get_indices(x)
    assert not np.array_equal(biased.numpy(), after.numpy())
    assert np.array_equal(before.numpy(), after.numpy())


def test_export_statistics_match_the_exported_tokens():
    tokens = np.asarray([[0, 1, 2], [0, 1, 2], [1, 2, 3], [2, 3, 4]], dtype=np.int64)
    stats = T.export_statistics(tokens)
    assert stats["raw_total"] == 4
    assert stats["raw_unique"] == 3
    assert stats["collision"] == pytest.approx(1.0 - 3 / 4)
    assert stats["occupancy"]["l1_unique"] == 3


def test_consistency_rejects_injected_unique_or_collision():
    tokens = np.asarray([[0, 1, 2], [0, 1, 2], [1, 2, 3], [2, 3, 4]], dtype=np.int64)
    stats = T.export_statistics(tokens)
    T.assert_export_consistency(tokens, stats["raw_unique"], stats["collision"])
    with pytest.raises(RuntimeError, match="raw_unique"):
        T.assert_export_consistency(tokens, stats["raw_unique"] + 1, stats["collision"])
    with pytest.raises(RuntimeError, match="collision"):
        T.assert_export_consistency(tokens, stats["raw_unique"], stats["collision"] + 0.01)


def test_zero_eta_biased_fields_are_zero_but_nonzero_eta_keeps_them():
    zero = T.biased_diagnostics(0.0, 0.25, 10, {"l1_unique": 4})
    assert zero == {"biased_collision": 0.0, "biased_raw_unique": 0, "biased_occupancy": {}}
    nonzero = T.biased_diagnostics(0.01, 0.25, 10, {"l1_unique": 4})
    assert nonzero["biased_collision"] == 0.25
    assert nonzero["biased_raw_unique"] == 10
    assert nonzero["biased_occupancy"] == {"l1_unique": 4}


def test_consistency_check_precedes_checkpoint_sid_and_train_end():
    source = (TREE / "train_rqvae.py").read_text()
    check = source.index("assert_export_consistency(raw_tokens")
    assert check < source.index("torch.save(", check)
    assert check < source.index("np.save(OUTPUT_SID", check)
    assert check < source.index('_record(', check)
    assert check < source.index('rank, "train_end"', check)
    assert 'if float(eta) == 0.0:' in source
    assert '"biased_collision": biased_collision' in source
    assert '"biased_raw_unique": biased_raw_unique' in source
