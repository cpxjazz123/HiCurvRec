from __future__ import annotations

from pathlib import Path

import numpy as np

from tools.stage5_runtime import service, target_worker

ROOT = Path(__file__).resolve().parents[3]
RQ2_SPECS = ("G_full", "G_p4", "G_k13", "G_c4", "G_uniform")


def _small_inputs() -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    views = [rng.normal(size=(8, 32)).astype(np.float32) for _ in range(3)]
    masks = [np.ones(8, dtype=bool) for _ in range(3)]
    ids = np.arange(8, dtype=np.int64)
    base = rng.normal(size=(8, 8)).astype(np.float32)
    sim = 0.5 * (base + base.T)
    np.fill_diagonal(sim, 1.0)
    sim = np.clip(sim, 0.0, 1.0).astype(np.float32)
    return views, masks, ids, sim


def test_stage5_supports_rq2_continuous_structural_input_specs() -> None:
    for spec in RQ2_SPECS:
        assert service.SUPPORTED_SPECS.get(spec) == spec
        assert target_worker.SUPPORTED_SPECS.get(spec) == spec
        assert service._normalize_spec(spec) == (spec, spec)
        config = target_worker.continuous_spec_view_config(spec)
        assert config["uniform_attention"] is (spec == "G_uniform")
        assert config["view_names"]


def test_continuous_relation_fusion_supports_single_view_and_uniform_fusion() -> None:
    views, masks, ids, sim = _small_inputs()
    common = dict(
        relation_item_ids=ids,
        similarity=sim,
        epochs=2,
        batch_size=2,
        event_count=4,
        lr=1e-3,
        weight_decay=1e-4,
        seed=42,
        relation_seed=42,
        device="cpu",
    )
    single = target_worker.train_continuous_relation_fusion(
        views[:1],
        masks[:1],
        view_names=("full_graph",),
        **common,
    )
    assert single["coords"].shape == (8, 32)
    assert single["fusion_stats"]["view_names"] == ["full_graph"]
    assert single["fusion_stats"]["uniform_attention"] is False
    assert single["fusion_stats"]["attention_scorers_frozen"] is False
    assert single["fusion_stats"]["ranking_loss"] is False
    assert single["fusion_stats"]["relation_supervision"] is True
    assert single["attention"]["valid"]["full_graph"]["mean"] == 1.0

    uniform = target_worker.train_continuous_relation_fusion(
        views,
        masks,
        view_names=("P4", "K1,3", "C4"),
        uniform_attention=True,
        **common,
    )
    assert uniform["coords"].shape == (8, 32)
    assert uniform["fusion_stats"]["view_names"] == ["P4", "K1,3", "C4"]
    assert uniform["fusion_stats"]["uniform_attention"] is True
    assert uniform["fusion_stats"]["attention_scorers_frozen"] is True
    assert uniform["fusion_stats"]["ranking_loss"] is False
    assert uniform["fusion_stats"]["candidate_weight_used"] is False
    for name in ("P4", "K1,3", "C4"):
        assert abs(uniform["attention"]["valid"][name]["mean"] - 1.0 / 3.0) < 1e-6
    assert np.allclose(
        np.linalg.norm(uniform["coords"][uniform["valid"]], axis=1),
        1.0,
        atol=1e-5,
        rtol=0.0,
    )
