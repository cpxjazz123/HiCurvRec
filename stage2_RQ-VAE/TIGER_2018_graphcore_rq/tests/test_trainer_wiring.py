"""Issue #460: trainer wiring for the L2 role bias and export cleanup."""
from __future__ import annotations

from pathlib import Path
import sys

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import train_rqvae as T  # noqa: E402


def test_fixed_constants_and_arm():
    assert T.ARM_NAME == "TIGER_2018_graphcore_rq"
    assert T.CORE_ETA == 0.01
    assert T.CODEBOOK_SIZE == (256, 256, 256)
    assert T.SK_EPSILON == 0.003
    assert T.SK_ITERS == 50


def test_role_prior_and_export_cleanup_are_wired():
    source = (TREE / "train_rqvae.py").read_text()
    assert "set_role_prior(role, role_mask, CORE_ETA)" in source
    assert "item_ids=ids" in source
    assert "clear_role_prior()" in source
    assert "core_role_sha256" in source
    assert "core_role_stats" in source
    assert "core_rolebar_control" in source


def test_kmeans_seed_and_frozen_later_paths_are_declared():
    source = (TREE / "model" / "layers.py").read_text()
    assert "random_state=42" in source
    cfg = T._tokenizer_config()
    assert cfg.codebook_num == 3
    assert cfg.codebook_size == (256, 256, 256)
    assert cfg.sk_epsilon == 0.003
    assert cfg.sk_iters == 50
