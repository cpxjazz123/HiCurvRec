"""Wiring and contract tests for the MotifGraphSID trainer."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

TREE = Path(__file__).resolve().parents[1]
REPO = TREE.parents[1]
sys.path.insert(0, str(TREE))
import train_rqvae as T  # noqa: E402


def test_frozen_contract_constants_and_config_identity():
    assert T.ARM_NAME == "TIGER_2018_motifgraphsid_v75_hyperbolic_rq"
    assert T.EPOCHS == 1000
    assert T.BATCH_SIZE_PER_RANK == 4096
    assert T.GLOBAL_BATCH_SIZE == 16384
    assert T.CODEBOOK_NUM == 3
    assert T.CODEBOOK_SIZE == (256, 256, 256)
    assert T.CODEBOOK_DIM == 32
    assert T.SEED == 42
    assert T.accumulation_steps(4) == 1
    assert T.accumulation_steps(2) == 2
    assert T.accumulation_steps(1) == 4
    for world in (1, 2, 4):
        assert T.BATCH_SIZE_PER_RANK * world * T.accumulation_steps(world) == 16384
    assert T.CONFIG.sha256 == __import__("hashlib").sha256(
        (TREE / "config" / "train_config.json").read_bytes()
    ).hexdigest()


def test_accumulation_boundaries_and_single_card_contract():
    due = [T.optimizer_step_due(i, 10, 4) for i in range(10)]
    assert due == [False, False, False, True, False, False, False, True, False, True]
    assert [i for i in range(7) if T.optimizer_step_due(i, 7, 4)] == [3, 6]
    assert T.SINGLE_GPU_ENV == "GENREC_SINGLE_GPU"


def test_fixed_structure_weight_and_switch_gate():
    assert T.STRUCTURE_ENABLED is True
    assert T.STRUCTURE_WEIGHT == 0.05
    assert T.STRUCTURE_HUBER_DELTA == 1.0
    assert T.STRUCTURE_COORD_DIM == 32
    assert T.STRUCTURE_SPACE == "hyperbolic_tangent"
    assert T.structure_weight(1) == 0.05
    assert T.structure_weight(1000) == 0.05
    original = T.STRUCTURE_ENABLED
    try:
        T.STRUCTURE_ENABLED = False
        assert T.structure_weight(500) == 0.0
    finally:
        T.STRUCTURE_ENABLED = original


def test_frozen_v29_attention_weighted_reverse_consensus_consistency_dual_geometry_fusion_target_loads_unit_scale():
    target = T.HyperbolicTarget()
    assert target.coverage == 9885 / 9922
    assert target.catalog_size == 9913
    assert target.event_count == 24734
    assert target.target_space == "hyperbolic_tangent"
    norms = np.linalg.norm(target.coords[target.valid], axis=1)
    assert np.isfinite(norms).all()
    assert np.allclose(norms, 1.0, atol=1e-5, rtol=0.0)
    assert np.any(target.coords[~target.valid] == 0.0)
    assert target.curvature == 1.0


def test_occupancy_and_extension_contract():
    tokens = np.asarray([[0, 0, 0], [0, 0, 0], [1, 0, 2], [1, 1, 2]], dtype=np.int64)
    result = T.level_occupancy(tokens)
    assert result["l1_unique"] == 2
    assert result["l1_max_bucket"] == 2
    assert result["l2_unique"] == 2
    assert result["l2_max_bucket"] == 3
    assert result["l3_unique"] == 2
    assert result["l3_max_bucket"] == 2
    sid = T._extend_collisions(tokens, [256, 256, 256])
    assert sid.shape == (4, 4)
    assert len(np.unique(sid, axis=0)) == 4


def test_kmeans_seed_and_candidate_mechanism_identity():
    source = (TREE / "model" / "layers.py").read_text()
    assert "random_state=42" in source
    trainer = (TREE / "train_rqvae.py").read_text()
    assert "HyperbolicTarget(" in trainer
    assert "structure_distillation_loss(" in trainer
    assert "TIGER_2018_motifgraphsid_v75_hyperbolic_rq" in trainer
    assert "structure_distillation_loss(" in trainer
    assert " = residual_unit_shell_hyperbolic_structure_distillation_loss(" not in trainer
    assert " = active_prototype_residual_unit_shell_hyperbolic_structure_distillation_loss(" not in trainer
    assert "motifgraphsid_hyperbolic_lorentz_quantization_distance_v41_target_pure_huber_readout" in trainer
    assert 'build_distance(CONFIG, name="hyperbolic_lorentz")' in trainer
    motifgraphsid = (TREE / "motifgraphsid.py").read_text()
    assert "motifgraphsid_target_v41_hyperbolic.npz" in motifgraphsid
    assert "4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574" in motifgraphsid
    registry = (TREE / "distances" / "__init__.py").read_text()
    assert "hyperbolic_lorentz" in registry
    metric_module = TREE / "distances" / "hyperbolic_distance.py"
    assert metric_module.is_file()
    metric_source = metric_module.read_text()
    assert "NAME = \"hyperbolic_lorentz\"" in metric_source
    assert "CURVATURE = 1.0" in metric_source
    assert "EPS = 1e-6" in metric_source
    assert "graphcoord" not in trainer
    assert "checkpoint_selection" in trainer
