"""Trainer wiring for issue #378: ramp, occupancy helper and export constants."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import train_rqvae as T  # noqa: E402


def test_ramp_matches_the_frozen_contract():
    assert T.GRAPH_WEIGHT_MAX == 0.02
    assert T.RAMP_START_EPOCH == 500
    assert T.graph_weight(1) == 0.0
    assert T.graph_weight(500) == 0.0
    assert T.graph_weight(750) == 0.01
    assert T.graph_weight(1000) == 0.02
    assert T.graph_weight(1001) == 0.02


def test_occupancy_reports_unique_and_max_bucket():
    tokens = np.asarray([[0, 0, 0], [0, 0, 0], [1, 0, 2], [1, 1, 2]], dtype=np.int64)
    result = T.level_occupancy(tokens)
    assert result["l1_unique"] == 2
    assert result["l1_max_bucket"] == 2
    assert result["l2_unique"] == 2
    assert result["l2_max_bucket"] == 3
    assert result["l3_unique"] == 2
    assert result["l3_max_bucket"] == 2


def test_kmeans_seed_and_single_card_contract_are_declared():
    source = (TREE / "model" / "layers.py").read_text()
    assert 'random_state=42' in source
    assert T.SINGLE_GPU_ENV == "GENREC_SINGLE_GPU"


def test_issue522_field_and_anchor_constants_are_frozen():
    assert T.RICCI_RAMP_START_EPOCH == 500
    assert T.RICCI_WEIGHT_MAX == 0.1
    assert T.RICCI_DELTA == 0.1
    assert T.FIELD_LR_FACTOR == 5.0
    import ricci as RC
    assert RC.LAMBDA_RICCI == 0.1
    assert RC.TAU12 == 0.20 and RC.TAU3 == 0.10
    assert RC.CMAX_DEFAULT == 0.5
    source = (TREE / "train_rqvae.py").read_text()
    assert "motif_ricci_anchored_hierarchical_gyro" in source
    assert "return_parts=True" in source
