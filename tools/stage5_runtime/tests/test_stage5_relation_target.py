from __future__ import annotations

from pathlib import Path

import numpy as np

from tools.stage5_runtime import service, target_worker

ROOT = Path(__file__).resolve().parents[3]


def test_stage5_service_supports_euclidean_relation_spec() -> None:
    assert service.SUPPORTED_SPECS.get("E") == "E"
    assert service._normalize_spec("E") == ("E", "E")


def test_relation_update_schedule_matches_v3_event_budget() -> None:
    assert target_worker.relation_update_schedule(24772, 2048, 500) == {
        "updates_per_epoch": 13,
        "total_updates": 6500,
    }


def test_frozen_relation_pool_contract_matches_rq2_manifest() -> None:
    loaded = target_worker.load_relation_supervision_pools(ROOT)
    assert loaded["pools_sha256"] == (
        "412744d477d577b8a18c12d28111220e1957e7790553ea03112ea1a1df209e40"
    )
    assert loaded["metadata_sha256"] == (
        "4bdb711a2a16fe7a7817b58a9d7d3594dd933c116d1ba6802142b158cad8d167"
    )
    assert loaded["item_ids"].shape == (3087,)
    assert loaded["labels"].shape == (6, 3087)
    assert loaded["metadata"]["source_split"] == "train"
    assert loaded["metadata"]["source_sha256"] == (
        "813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790"
    )
    assert loaded["metadata"]["support_min"] == 10
    assert loaded["metadata"]["thresholds"] == [
        0.83, 0.828, 0.825, 0.82, 0.81, 0.8,
    ]
    assert loaded["metadata"]["pool_size"] == 32768
    assert loaded["metadata"]["seed"] == 42
    assert sorted(loaded["pools"]) == [1, 2, 3, 4, 5]


def test_relation_only_training_is_deterministic_and_has_no_ranking_loss() -> None:
    rng = np.random.default_rng(0)
    views = [
        rng.normal(size=(8, 32)).astype(np.float32)
        for _ in range(3)
    ]
    valids = [np.ones(8, dtype=bool) for _ in range(3)]
    pools = {
        level: {
            "fine": (np.array([0, 3, 4]), np.array([1, 2, 5])),
            "coarse": (np.array([0, 3, 6]), np.array([2, 4, 7])),
            "inter": (np.array([0, 1, 6]), np.array([7, 5, 3])),
        }
        for level in range(1, 6)
    }
    kwargs = dict(
        relation_item_ids=np.arange(8, dtype=np.int64),
        pools=pools,
        epochs=1,
        batch_size=2,
        event_count=4,
        lr=1e-3,
        weight_decay=1e-4,
        seed=42,
        relation_seed=42,
        device="cpu",
    )
    first = target_worker.train_relation_fusion(views, valids, **kwargs)
    second = target_worker.train_relation_fusion(views, valids, **kwargs)
    assert np.array_equal(
        first["coords"].view(np.uint32), second["coords"].view(np.uint32)
    )
    assert first["coords"].shape == (8, 32)
    assert first["valid"].shape == (8,)
    assert first["fusion_stats"]["updates_per_epoch"] == 2
    assert first["fusion_stats"]["total_updates"] == 2
    assert first["fusion_stats"]["ranking_loss"] is False
    assert first["fusion_stats"]["relation_supervision"] is True
    assert first["fusion_stats"]["candidate_weight_used"] is False
    assert "candidate_weight" not in first
    assert set(first["attention"]["valid"]) == {"P4", "K1,3", "C4"}
    assert float(first["fusion_stats"]["final_loss"]) >= 0.0
    norms = np.linalg.norm(
        first["coords"][first["valid"]], axis=1
    )
    assert np.allclose(norms, 1.0, atol=1e-5, rtol=0.0)


def test_stage5_service_supports_same_anchor_relation_spec() -> None:
    assert service.SUPPORTED_SPECS.get("F") == "F"
    assert service._normalize_spec("F") == ("F", "F")


def test_same_anchor_pools_share_anchor_and_respect_relation_classes() -> None:
    labels = np.array(
        [
            [0, 0, 0, 0, 1, 1, 1, 1],
            [0, 0, 1, 1, 2, 2, 3, 3],
        ],
        dtype=np.int32,
    )
    from tools.research.rq2_multigranularity_geometry import (
        build_same_anchor_relation_pools,
        sample_same_anchor_relation_pairs,
    )

    pools = build_same_anchor_relation_pools(
        labels, pool_size=16, seed=7
    )
    assert sorted(pools) == [1]
    pool = pools[1]
    assert set(pool) == {"anchor", "fine", "coarse", "inter"}
    assert pool["anchor"].shape == (16,)
    sampled = sample_same_anchor_relation_pairs(
        pools, np.random.default_rng(11), per_class=6
    )
    level = sampled[1]
    assert level["anchor"].shape == (6,)
    coarse = labels[0]
    fine = labels[1]
    for index in range(6):
        anchor = int(level["anchor"][index])
        fine_neighbor = int(level["fine"][index])
        coarse_neighbor = int(level["coarse"][index])
        inter_neighbor = int(level["inter"][index])
        assert anchor != fine_neighbor
        assert fine[anchor] == fine[fine_neighbor]
        assert coarse[anchor] == coarse[coarse_neighbor]
        assert fine[anchor] != fine[coarse_neighbor]
        assert coarse[anchor] != coarse[inter_neighbor]


def test_same_anchor_relation_training_is_deterministic_and_carries_anchor_mode() -> None:
    labels = np.array(
        [
            [0, 0, 0, 0, 1, 1, 1, 1],
            [0, 0, 1, 1, 2, 2, 3, 3],
        ],
        dtype=np.int32,
    )
    rng = np.random.default_rng(0)
    views = [
        rng.normal(size=(8, 32)).astype(np.float32)
        for _ in range(3)
    ]
    valids = [np.ones(8, dtype=bool) for _ in range(3)]
    kwargs = dict(
        relation_item_ids=np.arange(8, dtype=np.int64),
        pools=None,
        anchor_labels=labels,
        epochs=1,
        batch_size=2,
        event_count=4,
        lr=1e-3,
        weight_decay=1e-4,
        seed=42,
        relation_seed=42,
        device="cpu",
    )
    first = target_worker.train_relation_fusion(views, valids, **kwargs)
    second = target_worker.train_relation_fusion(views, valids, **kwargs)
    assert np.array_equal(
        first["coords"].view(np.uint32), second["coords"].view(np.uint32)
    )
    assert first["fusion_stats"]["relation_loss_only"] is True
    assert first["fusion_stats"]["relation_sampling_mode"] == "same_anchor"
    assert first["fusion_stats"]["candidate_weight_used"] is False
    assert first["pair_distances"]["sampling_mode"] == "same_anchor"
    norms = np.linalg.norm(first["coords"][first["valid"]], axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5, rtol=0.0)
