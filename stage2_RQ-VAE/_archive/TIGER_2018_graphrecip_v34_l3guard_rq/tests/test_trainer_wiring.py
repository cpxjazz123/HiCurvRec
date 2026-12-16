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


def test_v34_delayed_l3_wiring_and_no_v26_fallback():
    source = (TREE / "train_rqvae.py").read_text()
    assert T.ARM_NAME == "TIGER_2018_graphrecip_v34_l3guard_rq"
    assert T.L3_TARGET_START_EPOCH == 500
    assert T.L3_TARGET_GAIN == 0.1
    assert T.L3_TARGET_STRENGTH == 0.01
    assert "v34_l3guard" in source
    assert "V26" not in source
    for token in ("forman", "degree", "ollivier", "jaccard", "triangle_closure"):
        assert token not in source.lower()
