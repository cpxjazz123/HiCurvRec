"""Issue #428: the real candidate config builds a GritVQLayer on every level."""
from __future__ import annotations

import sys
from pathlib import Path

TREE = Path("stage2_RQ-VAE/TIGER_2018_grit3_rq")
sys.path.insert(0, str(TREE))
from train_config import load_train_config  # noqa: E402
from model.model import RQVAE  # noqa: E402
from model.layers import GritVQLayer  # noqa: E402
import train_rqvae as trainer_entry  # noqa: E402


def test_real_config_selects_grit_on_every_level():
    config = load_train_config(TREE / "config/train_config.json")
    assert config.VQ_TYPE == "grit"
    model = RQVAE(trainer_entry._tokenizer_config(), in_dim=768)
    levels = list(model.rq.vq_layers)
    assert levels and all(isinstance(layer, GritVQLayer) for layer in levels)
    assert all(layer.transform.weight.shape == (layer.dim, layer.dim) for layer in levels)


def test_unknown_vq_type_still_rejected():
    import tempfile, json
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
