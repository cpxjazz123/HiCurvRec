"""Issue #456: the trainer must wire the bias and clear it before export."""
from __future__ import annotations

from pathlib import Path
import sys

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import train_rqvae as T  # noqa: E402


def test_fixed_mechanism_constants_and_arm_name():
    assert T.ARM_NAME == "TIGER_2018_graphtri_rq"
    assert T.TRIANGLE_ETA == 0.01
    assert T.CODEBOOK_SIZE == (256, 256, 256)
    assert T.SK_EPSILON == 0.003
    assert T.SK_ITERS == 50


def test_trainer_refreshes_and_clears_the_first_level_bias():
    source = (TREE / "train_rqvae.py").read_text()
    assert "refresh_triangle_bias" in source
    assert "set_assignment_bias" in source
    assert "clear_assignment_bias" in source
    assert "triangle_tau_sha256" in source
    assert "triangle_bias_sha256" in source
    assert '"triangle_closure"' in source
    assert '"code_bias"' in source
    assert source.index("clear_assignment_bias") < source.index("raw_module.get_indices")


def test_kmeans_keeps_the_frozen_seed_and_the_later_levels_are_unchanged():
    source = (TREE / "model" / "layers.py").read_text()
    assert "random_state=42" in source
    model_cfg = T._tokenizer_config()
    assert model_cfg.codebook_num == 3
    assert model_cfg.codebook_size == (256, 256, 256)
    assert model_cfg.sk_epsilon == 0.003
    assert model_cfg.sk_iters == 50
