"""Issue #1108/#1109: L3-only four-block calibrated curvature selection."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
BASE = ROOT / "stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq"
STEP0 = ROOT / "results/research/issue1109/calibration"
sys.path.insert(0, str(TREE))

import model.layers as L  # noqa: E402
from model import RQVAE  # noqa: E402


def _load_layers(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mixed_layer(size: int = 32) -> L.VQLayer:
    layer = L.VQLayer(size, 32)
    layer.level = 3
    layer.use_mixed_selection = True
    return layer


@pytest.fixture(scope="module")
def baseline_layers():
    return _load_layers(BASE / "model/layers.py", "baseline_layers_1109")


def _cfg() -> SimpleNamespace:
    return SimpleNamespace(
        hidden_sizes=(16,),
        codebook_num=3,
        codebook_size=(256, 256, 256),
        codebook_dim=32,
        dropout=0.0,
        beta=0.25,
        vq_type="vq",
        ema_decay=0.99,
        fix_code_embs=False,
        sk_epsilon=-1.0,
        sk_iters=-1,
    )


def test_zero_curvature_distance_and_selection_equal_phase1(baseline_layers):
    torch.manual_seed(42)
    base = baseline_layers.VQLayer(256, 32)
    new = _mixed_layer(256)
    new.load_state_dict(base.state_dict())
    x = torch.randn(97, 32)
    base_cost = base._distances(x)
    zero_cost = L.mixed_curvature_distances(
        x, new.get_code_embs(), (0.0, 0.0, 0.0, 0.0), L.MIXED_BLOCK_SCALES
    )
    assert torch.equal(zero_cost, base_cost)
    assert torch.equal(torch.argmin(zero_cost, dim=1), torch.argmin(base_cost, dim=1))


def test_vqlayer_zero_curvature_uses_phase1_argmin(baseline_layers, monkeypatch):
    torch.manual_seed(7)
    base = baseline_layers.VQLayer(64, 32)
    new = _mixed_layer(64)
    new.load_state_dict(base.state_dict())
    monkeypatch.setattr(L, "MIXED_CURVATURES", (0.0, 0.0, 0.0, 0.0))
    x = torch.randn(41, 32)
    assert torch.equal(new._distances(x), base._distances(x))
    assert torch.equal(
        new._indices(new._distances(x), False),
        base._indices(base._distances(x), False),
    )


def test_l3_only_flags_and_l1_l2_euclidean():
    model = RQVAE(_cfg(), in_dim=32)
    layers = list(model.rq.vq_layers)
    assert [layer.level for layer in layers] == [1, 2, 3]
    assert [layer.use_mixed_selection for layer in layers] == [False, False, True]
    x = torch.randn(9, 32)
    for layer in layers[:2]:
        assert torch.equal(layer._distances(x), layer._euclidean_distances(x))
    assert layers[2]._distances(x).shape == (9, 256)


def test_l3_only_zero_curvature_equals_euclidean(monkeypatch):
    model = RQVAE(_cfg(), in_dim=32)
    layer = model.rq.vq_layers[2]
    x = torch.randn(23, 32)
    monkeypatch.setattr(L, "MIXED_CURVATURES", (0.0, 0.0, 0.0, 0.0))
    assert torch.equal(layer._distances(x), layer._euclidean_distances(x))
    assert torch.equal(
        layer._indices(layer._distances(x), False),
        torch.argmin(layer._euclidean_distances(x), dim=1),
    )


def test_known_hyperbolic_and_spherical_block_distance():
    x = torch.zeros(1, L.BLOCK_DIM, dtype=torch.float64)
    y = torch.zeros(1, L.BLOCK_DIM, dtype=torch.float64)
    r = torch.tensor(0.1, dtype=torch.float64)
    x[0, 0] = r
    d_neg = L._block_distance(x, y, torch.tensor(-1.0, dtype=torch.float64), torch.tensor(1.0, dtype=torch.float64))
    assert torch.allclose(d_neg, r.reshape(1), atol=1e-12, rtol=0)
    r_eff = r / (1.0 + (r / L._CURV_BETA) ** 4) ** 0.25
    d_pos = L._block_distance(x, y, torch.tensor(1.0, dtype=torch.float64), torch.tensor(1.0, dtype=torch.float64))
    assert torch.allclose(d_pos, r_eff.reshape(1), atol=1e-12, rtol=0)


def test_distance_symmetric_nonnegative_finite():
    torch.manual_seed(3)
    a = torch.randn(13, 32, dtype=torch.float64) * 0.2
    b = torch.randn(9, 32, dtype=torch.float64) * 0.2
    d = L.mixed_curvature_distances(a, b)
    d_rev = L.mixed_curvature_distances(b, a)
    assert d.shape == (13, 9)
    assert torch.isfinite(d).all()
    assert (d >= 0).all()
    assert torch.allclose(d, d_rev.t(), atol=1e-10, rtol=1e-10)


def test_gradcheck_through_projection_and_distance():
    torch.manual_seed(11)
    x = (torch.randn(3, 32, dtype=torch.float64) * 0.1).requires_grad_(True)
    code = (torch.randn(5, 32, dtype=torch.float64) * 0.1).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a, b: L.mixed_curvature_distances(a, b),
        (x, code),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
        fast_mode=True,
    )


def test_selection_matches_explicit_argmin_and_forward_indices():
    torch.manual_seed(5)
    layer = _mixed_layer(32)
    layer.eval()
    x = torch.randn(11, 32)
    with torch.no_grad():
        cost = L.mixed_curvature_distances(x, layer.get_code_embs())
    expected = torch.argmin(cost, dim=1)
    assert torch.equal(layer._indices(cost, False), expected)
    _, _, _, indices = layer(x)
    assert torch.equal(indices, expected)


def test_kmeans_initialisation_remains_euclidean(monkeypatch):
    layer = L.VQLayer(256, 32)
    x = torch.randn(300, 32)
    called = {"mixed": False}
    original = L.mixed_curvature_distances

    def guard(*args, **kwargs):
        called["mixed"] = True
        return original(*args, **kwargs)

    monkeypatch.setattr(L, "mixed_curvature_distances", guard)
    layer.init_codebook(x, torch.device("cpu"))
    assert called["mixed"] is False


def test_step0_target_calibration_and_four_block_alignment():
    import train_rqvae as trainer

    identity = json.loads((STEP0 / "target_identity.json").read_text())
    target = ROOT / identity["target_path"] if not Path(identity["target_path"]).is_absolute() else Path(identity["target_path"])
    assert trainer.MOTIF_TARGET == target
    assert _sha(target) == identity["target_sha256"]
    with np.load(target, allow_pickle=False) as data:
        assert str(data["content_digest"].item()) == identity["target_digest"]
        assert data["coords"].shape == (9922, 32)
        assert int(data["valid"].sum()) > 0
        assert np.array_equal(data["curvatures"], np.asarray(identity["curvatures"], dtype=np.float32))
        assert np.array_equal(data["block_scales"], np.asarray(identity["block_scales"], dtype=np.float32))
        assert np.allclose(data["curvatures"], np.asarray(L.MIXED_CURVATURES, dtype=np.float32))
        assert np.allclose(data["block_scales"], np.asarray(L.MIXED_BLOCK_SCALES, dtype=np.float32))
        assert (data["curvatures"][:2] < 0).all() and (data["curvatures"][2:] > 0).all()


def test_codebooks_target_and_model_boundaries_unchanged():
    import train_rqvae as trainer

    assert tuple(trainer.CODEBOOK_SIZE) == (256, 256, 256)
    identity = json.loads((STEP0 / "target_identity.json").read_text())
    target = Path(identity["target_path"])
    assert _sha(target) == identity["target_sha256"]
    with np.load(target, allow_pickle=False) as data:
        assert str(data["content_digest"].item()) == identity["target_digest"]

    # Only model/layers.py may differ inside model/.
    for name in ("model.py", "utils.py", "__init__.py"):
        assert _sha(TREE / "model" / name) == _sha(BASE / "model" / name), name
    assert _sha(TREE / "model/layers.py") != _sha(BASE / "model/layers.py")


def test_source_scan_has_no_old_family_components():
    text = (TREE / "model/layers.py").read_text()
    for token in (
        "edge_weight",
        "uniongraph",
        "geokernel",
        "per_motif",
        "codebook_size=512",
        "l1_prior",
        "l3_bias",
        "capacity",
    ):
        assert token not in text, token
