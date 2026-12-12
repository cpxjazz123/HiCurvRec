"""Issue #1089: pure-manifold L3 residual, phase-1 L1/L2, export and source guards."""
from __future__ import annotations
import copy, hashlib, json
from pathlib import Path
import sys
import numpy as np
import torch
TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))
import geokernel_v2_m4 as GK  # noqa: E402
import m4_l3residual as V2  # noqa: E402
import v26_l1assign as V26  # noqa: E402

def test_g0_is_bitwise_phase1_and_residual_zero(m4_data):
    g0 = m4_data["g0"]
    assert g0["l1_l2_bitwise_phase1"] is True
    assert np.array_equal(g0["on_coords"], m4_data["coords"])
    assert np.count_nonzero(g0["residual"]) == 0
    assert g0["target_digest"] == g0["frozen_digest"] == m4_data["digest"]
    assert g0["kernel_weight_all_one"] is True

def test_zero_curvature_is_zero_residual(m4_data):
    cal = copy.deepcopy(m4_data["cal"]); cal["curvatures"] = np.zeros(4)
    off = V2.build_targets(m4_data["coords"], m4_data["valid"], m4_data["graph"], m4_data["ids"], cal,
                           phase1_path=m4_data["target_path"], gain=0.1)
    assert off["l1_l2_bitwise_phase1"] is True
    assert np.count_nonzero(off["residual"]) == 0
    assert off["target_digest"] == off["frozen_digest"] == m4_data["digest"]
    assert off["kernel_min"] == off["kernel_max"] == 1.0

def test_on_residual_is_nonzero_and_l1_l2_bitwise(m4_data):
    on = m4_data["on"]
    assert on["l1_l2_bitwise_phase1"] is True
    assert np.count_nonzero(on["residual"]) > 0
    assert np.isfinite(on["residual"]).all()
    assert 0.0 < on["kernel_min"] <= 1.0 <= on["kernel_max"]
    assert on["target_digest"] != on["frozen_digest"]
    assert abs(float(np.abs(on["residual"]).max()) - 1.0) < 1e-6

def test_l1_strength_is_005_and_l3_residual_loss_grads(m4_data):
    import train_rqvae as T
    graph = V26._as_symmetric(m4_data["graph"])
    model = V26.RQVAE(T._tokenizer_config(), in_dim=768).cpu()
    weights = V26.edge_weights(graph, m4_data["coords"].astype(np.float64), m4_data["valid"])
    V26.install(model, weights, m4_data["coords"].astype(np.float64), m4_data["valid"],
                strength=0.0, graph=graph)
    assert type(model.rq.vq_layers[0]).__name__ != "L1GraphBiasVQ"
    V26.install(model, weights, m4_data["coords"].astype(np.float64), m4_data["valid"],
                strength=0.05, graph=graph)
    assert type(model.rq.vq_layers[0]).__name__ == "L1GraphBiasVQ"
    pred = torch.zeros(8, 32, requires_grad=True)
    target = torch.ones(8, 32) * 0.5
    loss = V2.l3_target_loss(pred, target, torch.ones(8, dtype=torch.bool), strength=0.01)
    loss.backward()
    assert pred.grad is not None and float(loss.detach()) > 0.0

def test_identity_hashes_are_frozen():
    identity = json.loads((TREE / "target_identity.json").read_text())
    assert identity["target_sha256"] == GK.TARGET_SHA256
    assert identity["target_digest"] == GK.TARGET_DIGEST
    assert identity["graph_sha256"] == GK.GRAPH_SHA256
    assert identity["calibration_sha256"] == hashlib.sha256(ROOT.joinpath(*GK.CALIBRATION_REL).read_bytes()).hexdigest()
    assert identity["source_tree"] == "stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphm4_singlecard_calib_rq"

def test_trainer_has_residual_not_bias_and_no_forbidden_sources():
    trainer = (TREE / "train_rqvae.py").read_text()
    assert "L3_TARGET_STRENGTH      = 0.01" in trainer
    assert "L1_BIAS_STRENGTH        = 0.05" in trainer
    assert "pred_l3 = raw_module.rq.vq_layers[2].embed_code(batch_tokens[:, 2])" in trainer
    assert "install_l3_bias" not in trainer
    for name in ("m4_l3residual.py", "geokernel_v2_m4.py", "train_rqvae.py"):
        src = (TREE / name).read_text().lower()
        for token in ("forman", "ollivier", "jaccard", "triangle_closure", "graphrecip", "issue729", "issue956"):
            assert token not in src, (name, token)
    assert "L3CurvatureBiasVQ" not in (TREE / "m4_l3residual.py").read_text()

def test_export_load_smoke(m4_data):
    import train_rqvae as T
    graph = V26._as_symmetric(m4_data["graph"])
    model = V26.RQVAE(T._tokenizer_config(), in_dim=768).cpu()
    weights = V26.edge_weights(graph, m4_data["coords"].astype(np.float64), m4_data["valid"])
    V26.install(model, weights, m4_data["coords"].astype(np.float64), m4_data["valid"], strength=0.05, graph=graph)
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    other = V26.RQVAE(T._tokenizer_config(), in_dim=768).cpu()
    result = other.load_state_dict(state)
    assert result.missing_keys == [] and result.unexpected_keys == []
    assert type(other.rq.vq_layers[0]).__name__ == "L1GraphBiasVQ"
