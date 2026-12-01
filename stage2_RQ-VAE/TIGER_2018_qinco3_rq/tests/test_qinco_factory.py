"""Issue #430: the real candidate config builds level 1 base + conditional levels."""
from __future__ import annotations

import sys
from pathlib import Path

TREE = Path("stage2_RQ-VAE/TIGER_2018_qinco3_rq")
sys.path.insert(0, str(TREE))
from train_config import load_train_config  # noqa: E402
from model.model import RQVAE  # noqa: E402
from model.layers import QincoVQLayer  # noqa: E402
import train_rqvae as trainer_entry  # noqa: E402


def test_real_config_builds_base_then_conditional_levels():
    config = load_train_config(TREE / "config/train_config.json")
    assert config.VQ_TYPE == "qinco"
    model = RQVAE(trainer_entry._tokenizer_config(), in_dim=768)
    levels = list(model.rq.vq_layers)
    assert all(isinstance(layer, QincoVQLayer) for layer in levels)
    assert levels[0].conditional is False
    assert all(layer.conditional is True for layer in levels[1:])
