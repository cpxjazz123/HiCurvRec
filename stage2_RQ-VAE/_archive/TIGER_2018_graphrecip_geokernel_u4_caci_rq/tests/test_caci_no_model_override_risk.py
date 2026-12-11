"""Issue #1046: a model whose buffers cannot be overwritten fails loudly."""
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import caci  # noqa: E402
import numpy as np


def _calibration():
    rng = np.random.default_rng(4)
    return {"raw": rng.standard_normal((32, 32)), "curvatures": np.array([0.4, -0.9, 0.2, 1.1]),
            "block_scales": np.ones(4), "valid": np.ones(32, dtype=bool)}


def test_missing_codebook_interface_fails_loudly():
    class Model:
        pass
    with pytest.raises(RuntimeError):
        caci.initialise(Model(), __import__("torch").randn(32, 8), _calibration())


def test_layer_without_copy_hook_fails_loudly():
    layer = SimpleNamespace(n_embed=8)
    model = SimpleNamespace(rq=SimpleNamespace(vq_layers=[layer]), encoder=lambda x: x)
    with pytest.raises(RuntimeError):
        caci.initialise(model, __import__("torch").randn(32, 8), _calibration())
