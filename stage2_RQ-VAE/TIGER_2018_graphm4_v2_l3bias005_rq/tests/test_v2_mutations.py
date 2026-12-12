"""Issue #1088 mutation sentinels; each test kills one plausible regression."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))

import geokernel_v2_m4 as GK  # noqa: E402
import v2_l3bias as V1  # noqa: E402


def test_mutation_g0_installs_l1_is_killed(m4_data):
    import train_rqvae as T
    import v26_l1assign as V26
    graph = V26._as_symmetric(m4_data["graph"])
    model = V26.RQVAE(T._tokenizer_config(), in_dim=768).cpu()
    weights = V26.edge_weights(graph, m4_data["coords"].astype(np.float64), m4_data["valid"])
    V26.install(model, weights, m4_data["coords"].astype(np.float64), m4_data["valid"], strength=0.0, graph=graph)
    assert type(model.rq.vq_layers[0]).__name__ != "L1GraphBiasVQ"


def test_mutation_g0_installs_l3_is_killed(m4_data):
    import train_rqvae as T
    import v26_l1assign as V26
    model = V26.RQVAE(T._tokenizer_config(), in_dim=768).cpu()
    V1.install_l3_bias(model, m4_data["on"]["on_coords"], m4_data["on"]["on_valid"], strength=0.0)
    assert type(model.rq.vq_layers[2]).__name__ != "L3CurvatureBiasVQ"


def test_mutation_l3_without_gate_is_killed(m4_data):
    import train_rqvae as T
    import v26_l1assign as V26
    model = V26.RQVAE(T._tokenizer_config(), in_dim=768).cpu()
    V1.install_l3_bias(model, m4_data["on"]["on_coords"], m4_data["on"]["on_valid"], strength=0.05)
    V1.set_batch_ids(None)
    with pytest.raises(RuntimeError, match="set_batch_ids"):
        layer = model.rq.vq_layers[2]
        layer._graph_bias(__import__("torch").zeros(2, 32))


def test_mutation_l1_l2_target_changed_is_killed(m4_data):
    changed = V1.build_targets(
        m4_data["coords"] + np.float32(1.0), m4_data["valid"],
        m4_data["graph"], m4_data["ids"], m4_data["cal"],
        phase1_path=ROOT.joinpath(*GK.FROZEN_TARGET_REL), gain=0.0,
    )
    assert changed["l1_l2_bitwise_phase1"] is False


def test_mutation_recip_calibration_or_graph_is_killed(m4_data):
    assert GK.CALIBRATION_REL == ("results", "research", "issue553", "motif_m4_curvdiff_coords.npz")
    assert GK.GRAPH_REL == ("assets", "behavior_graph_2018", "undirected.npz")
    for name in ("v2_l3bias.py", "geokernel_v2_m4.py", "v26_l1assign.py", "train_rqvae.py"):
        source = (TREE / name).read_text(encoding="utf-8").lower()
        assert "graphrecip" not in source
        assert "issue729" not in source
        assert "issue956" not in source
