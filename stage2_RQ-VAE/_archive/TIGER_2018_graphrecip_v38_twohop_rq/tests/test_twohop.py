"""Issue #1093: g=0 bitwise, two-hop active, normalization, source and export."""
from __future__ import annotations
import copy, hashlib, json
from pathlib import Path
import sys
import numpy as np
import torch
TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))
import geokernel_v36_recip as GK  # noqa: E402
import twohop_diffusion as TH  # noqa: E402


def test_g0_is_bitwise_phase1_and_hop_off(data):
    g0 = data["g0"]
    assert g0["gate"] == 0.0
    assert g0["W2"] .nnz == 0
    assert np.array_equal(g0["arrays"]["coords"], data["coords"])
    assert np.array_equal(g0["arrays"]["valid"], data["valid"])
    assert str(g0["arrays"]["content_digest"]) == data["digest"]
    assert g0["W2_added_edges"] == 0
    assert (g0["W"] - g0["W"].T).nnz == 0
    assert np.all(g0["W"].diagonal() == 0.0)


def test_zero_curvature_is_gate_off(data):
    cal = copy.deepcopy(data["cal"]); cal["curvatures"] = np.zeros(4)
    off = TH.build_target(data["graph"], data["ids"], calibration=cal, gain=0.1)
    assert off["gate"] == 0.0
    assert off["W2"].nnz == 0
    assert np.array_equal(off["arrays"]["coords"], data["coords"])
    assert str(off["arrays"]["content_digest"]) == data["digest"]


def test_on_is_positive_symmetric_zero_diag_and_normalized(data):
    on = data["on"]
    assert on["gate"] == 1.0
    assert on["W2_added_edges"] > 0
    assert on["W2"].nnz > 0
    assert (on["W"] - on["W"].T).nnz == 0
    assert np.all(on["W"].diagonal() == 0.0)
    assert np.all(on["W"].data > 0.0)
    assert np.isfinite(on["W"].data).all()
    assert abs(float(on["W"].max()) - 1.0) < 1e-12
    assert np.array_equal(on["arrays"]["coords"], data["coords"]) is False
    assert on["W2_added_edges"] >= on["W1_edges"] // 10


def test_target_identity_and_no_model_target_mutation():
    identity = json.loads((TREE / "target_identity.json").read_text())
    assert identity["target_sha256"] == "e0bb9189e6db2dfa755770a63efec0e61ee915ad0f1a6cf2cc0b015994cf6f23"
    assert Path(identity["target_path"]).name == "graphrecip_k64_base_coords.npz"
    assert identity["calibration_sha256"] == hashlib.sha256(ROOT.joinpath(*GK.CALIBRATION_REL).read_bytes()).hexdigest()


def test_source_scope_has_no_forbidden_terms_or_old_components():
    for name in ("twohop_diffusion.py", "train_rqvae.py"):
        src = (TREE / name).read_text().lower()
        for token in ("forman", "ollivier", "jaccard", "triangle_closure", "degree"):
            assert token not in src, (name, token)
        for old in ("install_l3_bias", "l3_target_loss", "v26_l1assign", "curvature_neighbourhood"):
            assert old not in src, (name, old)
    assert "w2 = (w1 @ w1)" in (TREE / "twohop_diffusion.py").read_text()
    assert "TWO_HOP_GAIN = 0.1" in (TREE / "train_rqvae.py").read_text()


def test_export_load_smoke(data):
    import train_rqvae as T
    model = T.RQVAE(T._tokenizer_config(), in_dim=768).cpu()
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    other = T.RQVAE(T._tokenizer_config(), in_dim=768).cpu()
    result = other.load_state_dict(state)
    assert result.missing_keys == [] and result.unexpected_keys == []
    assert not any("residual" in k or "context" in k for k in other.state_dict())
