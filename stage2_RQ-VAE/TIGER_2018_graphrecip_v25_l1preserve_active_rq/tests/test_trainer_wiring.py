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


def test_v25_builder_is_wired_into_the_trainer():
    source = (TREE / "train_rqvae.py").read_text()
    assert "import v25_edgeweight as EW" in source
    assert "EW.build_v25_target" in source
    assert "v25_target.rank" in source
    assert '"edge_weight": edge_weight_identity' in source
    assert T.ARM_NAME == "TIGER_2018_graphrecip_v25_l1preserve_active_rq"


def test_model_files_are_byte_identical_to_the_copy_base():
    import hashlib
    base = TREE.parents[0] / "euclidean_5motif" / "TIGER_2018_graphrecip_k64_base_rq"
    for name in ("__init__.py", "layers.py", "model.py", "utils.py"):
        active = (TREE / "model" / name).read_bytes()
        reference = (base / "model" / name).read_bytes()
        assert hashlib.sha256(active).hexdigest() == hashlib.sha256(reference).hexdigest(), name
