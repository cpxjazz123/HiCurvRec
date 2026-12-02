"""Issue #460: export SID statistics must be computed after clearing the role bias."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import train_rqvae as T  # noqa: E402


def test_export_statistics_match_exported_tokens():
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


def test_zero_eta_biased_fields_are_zero_and_nonzero_keeps_diagnostics():
    zero = T.biased_diagnostics(0.0, 0.25, 10, {"l1_unique": 4})
    assert zero == {"biased_collision": 0.0, "biased_raw_unique": 0, "biased_occupancy": {}}
    nonzero = T.biased_diagnostics(0.01, 0.25, 10, {"l1_unique": 4})
    assert nonzero["biased_collision"] == 0.25
    assert nonzero["biased_raw_unique"] == 10
    assert nonzero["biased_occupancy"] == {"l1_unique": 4}


def test_clear_occurs_before_export_and_assertions_precede_writes():
    source = (TREE / "train_rqvae.py").read_text()
    assert source.index("clear_role_prior()") < source.index("export_statistics(raw_tokens)")
    check = source.index("assert_export_consistency(raw_tokens")
    assert check < source.index("torch.save(", check)
    assert check < source.index("np.save(OUTPUT_SID", check)
    assert check < source.index("rank, \"train_end\"", check)
    assert '"biased_collision": biased_collision' in source
    assert '"biased_raw_unique": biased_raw_unique' in source
    assert '"core_shell"' in source
