"""Issue #429: the real candidate config builds a RotVQLayer on every level."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

TREE = Path("stage2_RQ-VAE/reproduce/TIGER_2018_rot2_rq")
sys.path.insert(0, str(TREE))
from train_config import load_train_config  # noqa: E402
from model.model import RQVAE  # noqa: E402
from model.layers import RotVQLayer  # noqa: E402
import train_rqvae as trainer_entry  # noqa: E402


def test_real_config_selects_rot_on_every_level():
    config = load_train_config(TREE / "config/train_config.json")
    assert config.VQ_TYPE == "rot"
    model = RQVAE(trainer_entry._tokenizer_config(), in_dim=768)
    levels = list(model.rq.vq_layers)
    assert levels and all(isinstance(layer, RotVQLayer) for layer in levels)


def test_unknown_vq_type_still_rejected():
    payload = json.loads((TREE / "config/train_config.json").read_text())
    payload["VQ_TYPE"] = "not_a_quantiser"
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump(payload, handle)
        path = Path(handle.name)
    try:
        load_train_config(path)
    except Exception as exc:
        assert "VQ_TYPE" in str(exc)
    else:
        raise AssertionError("an unknown vq_type must still be rejected")
    path.unlink()


def test_reconstruction_value_is_the_hard_cumulative_q():
    """Issue #632: the decoder sees the cumulative hard Q, unchanged by the STE."""
    import torch

    config = load_train_config(TREE / "config/train_config.json")
    model = RQVAE(trainer_entry._tokenizer_config(), in_dim=768)
    x = torch.randn(4, 768)
    with torch.no_grad():
        quantized, _, _, _ = model.rq(model.encoder(x))
        expected = model.decoder(quantized)
        reconstructed, _, _, tokens_true = model(x)
    assert torch.allclose(reconstructed, expected, atol=1e-6)
    # the SID stays the per-level hard codes
    assert torch.equal(
        model.get_indices(x), tokens_true)
