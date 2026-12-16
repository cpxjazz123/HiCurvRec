"""Issue #1089 mutation sentinels."""
from __future__ import annotations
from pathlib import Path
import sys
import numpy as np
import pytest
TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))
import geokernel_v2_m4 as GK  # noqa: E402
import m4_l3residual as V2  # noqa: E402

def test_mutation_g0_installs_l1(m4_data):
    import train_rqvae as T
    import v26_l1assign as V26
    graph = V26._as_symmetric(m4_data["graph"])
    model = V26.RQVAE(T._tokenizer_config(), in_dim=768).cpu()
    weights = V26.edge_weights(graph, m4_data["coords"].astype(np.float64), m4_data["valid"])
    V26.install(model, weights, m4_data["coords"].astype(np.float64), m4_data["valid"], strength=0.0, graph=graph)
    assert type(model.rq.vq_layers[0]).__name__ != "L1GraphBiasVQ"

def test_mutation_g0_nonzero_residual(m4_data):
    assert np.count_nonzero(m4_data["g0"]["residual"]) == 0
    assert m4_data["g0"]["target_digest"] == m4_data["digest"]

def test_mutation_l3_residual_as_bias(m4_data):
    assert "L3CurvatureBiasVQ" not in (TREE / "m4_l3residual.py").read_text()
    assert "install_l3_bias" not in (TREE / "train_rqvae.py").read_text()

def test_mutation_l1_l2_target_changed(m4_data):
    changed = V2.build_targets(m4_data["coords"] + np.float32(1.0), m4_data["valid"],
                               m4_data["graph"], m4_data["ids"], m4_data["cal"],
                               phase1_path=m4_data["target_path"], gain=0.0)
    assert changed["l1_l2_bitwise_phase1"] is False

def test_mutation_recip_inputs(m4_data):
    assert GK.CALIBRATION_REL == ("results", "research", "issue553", "motif_m4_curvdiff_coords.npz")
    assert GK.GRAPH_REL == ("assets", "behavior_graph_2018", "undirected.npz")
    for name in ("m4_l3residual.py", "geokernel_v2_m4.py", "v26_l1assign.py", "train_rqvae.py"):
        src = (TREE / name).read_text().lower()
        assert "graphrecip" not in src and "issue729" not in src and "issue956" not in src
