"""Issue #1096: g=0 bitwise, node potential, normalization, source and model."""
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
import graphrecip as GM3  # noqa: E402
import k64_coords as K64  # noqa: E402
import nodepot_edgeweight as NP  # noqa: E402


def test_g0_is_bitwise_phase1(data):
    g0 = data["g0"]
    assert g0["gate"] == 0.0
    assert np.array_equal(g0["arrays"]["coords"], data["coords"])
    assert np.array_equal(g0["arrays"]["valid"], data["valid"])
    assert str(g0["arrays"]["content_digest"]) == data["digest"]
    assert np.allclose(g0["W"].data, 1.0)


def test_zero_curvature_is_gate_off(data):
    cal = copy.deepcopy(data["cal"]); cal["curvatures"] = np.zeros(4)
    off = NP.build_targets(data["graph"], data["ids"], cal, phase1_path=data["target_path"], g=1.0)
    assert off["gate"] == 0.0
    assert np.array_equal(off["arrays"]["coords"], data["coords"])
    assert str(off["arrays"]["content_digest"]) == data["digest"]


def test_on_node_kernel_is_positive_symmetric_normalized(data):
    on = data["on"]
    assert on["gate"] == 1.0
    assert 0.0 < on["K_min"] <= on["K_max"] <= 1.0
    assert np.isfinite(on["node_curvature"]).all()
    w = on["W"]
    assert (w - w.T).nnz == 0
    assert np.all(w.diagonal() == 0.0)
    assert np.all(w.data > 0.0) and np.isfinite(w.data).all()
    assert abs(float(w.max()) - 1.0) < 1e-12
    assert np.array_equal(on["arrays"]["coords"], data["coords"]) is False
    assert np.count_nonzero(on["node_curvature"]) > 0
    assert (on["node_curvature"] > 0).any() and (on["node_curvature"] < 0).any()


def test_gate_uses_node_scalar_zero(data):
    cal = copy.deepcopy(data["cal"])
    cal["raw"] = np.zeros_like(cal["raw"])
    out = NP.build_targets(data["graph"], data["ids"], cal, phase1_path=data["target_path"], g=1.0)
    assert out["gate"] == 0.0
    assert np.array_equal(out["arrays"]["coords"], data["coords"])
    assert str(out["arrays"]["content_digest"]) == data["digest"]


def test_k64_construction_matches_phase1_target(data):
    base = GM3.reciprocal_adjacency(data["graph"])
    arrays, diag = K64.build_arrays(base, data["ids"], seed=42, rank=32)
    assert np.array_equal(arrays["coords"], data["coords"])
    assert str(arrays["content_digest"]) == data["digest"]
    assert diag["svd_k"] == 64


def test_kernel_diagonal_explicit_zero(data):
    c = data["on"]["node_curvature"]
    k = NP.edge_kernel(c, np.array([0, 1]), np.array([0, 2]))
    assert k[0] == 0.0
    assert k[1] > 0.0


def test_kernel_gradcheck():
    ci = torch.tensor([0.3, -0.7, 1.1], dtype=torch.float64, requires_grad=True)
    cj = torch.tensor([-0.2, 0.4, 0.9], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(NP.torch_kernel, (ci, cj), eps=1e-6, atol=1e-6)


def test_identity_hashes():
    identity = json.loads((TREE / "target_identity.json").read_text())
    assert identity["target_sha256"] == "e0bb9189e6db2dfa755770a63efec0e61ee915ad0f1a6cf2cc0b015994cf6f23"
    assert identity["target_digest"] == "49c1d01c69f3eae544dd35c2f3a0760d9333f1f855856be0674c94fb11ee7130"
    assert identity["calibration_sha256"] == hashlib.sha256(ROOT.joinpath(*GK.CALIBRATION_REL).read_bytes()).hexdigest()
    assert identity["graph_sha256"] == "775f99b72897e3b3045d81b31fc0432f5e936da2aec3b1eb67524ba6267ba0fc"


def test_source_scope_and_model():
    trainer = (TREE / "train_rqvae.py").read_text()
    assert "NODEPOT_GATE = 1.0" in trainer
    assert "NP.build_targets" in trainer
    for name in ("nodepot_edgeweight.py", "canp.py", "train_rqvae.py"):
        src = (TREE / name).read_text().lower()
        for token in ("forman", "ollivier", "jaccard", "triangle_closure", "degree"):
            assert token not in src, (name, token)
        for old in ("install_l3_bias", "l3_target_loss", "v26_l1assign", "twohop", "w2"):
            assert old not in src, (name, old)
    assert (TREE / "model").is_dir()
    assert len(list((TREE / "model").glob("*.py"))) == 4


def test_export_load_is_model_only():
    import train_rqvae as T
    model = T.RQVAE(T._tokenizer_config(), in_dim=768).cpu()
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    other = T.RQVAE(T._tokenizer_config(), in_dim=768).cpu()
    result = other.load_state_dict(state)
    assert result.missing_keys == [] and result.unexpected_keys == []
    assert not any("residual" in k or "context" in k for k in other.state_dict())
