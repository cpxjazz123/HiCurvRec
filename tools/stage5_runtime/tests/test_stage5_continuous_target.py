from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from tools.research import continuous_relation_supervision as C
from tools.stage5_runtime import service, target_worker

ROOT = Path(__file__).resolve().parents[3]


def test_stage5_service_supports_continuous_similarity_spec() -> None:
    assert service.SUPPORTED_SPECS.get("G") == "G"
    assert service._normalize_spec("G") == ("G", "G")
    assert target_worker.SUPPORTED_SPECS.get("G") == "G"


def test_frozen_continuous_supervision_contract() -> None:
    loaded = target_worker.load_continuous_relation_supervision(ROOT)
    assert loaded["item_ids"].shape == (3087,)
    assert loaded["similarity"].shape == (3087, 3087)
    assert loaded["similarity"].dtype == np.float32
    assert np.array_equal(loaded["item_ids"], loaded["hierarchy_item_ids"])
    assert np.allclose(
        loaded["similarity"], loaded["similarity"].T, atol=1e-6, rtol=0.0
    )
    assert float(loaded["similarity"].min()) >= 0.0
    assert float(loaded["similarity"].max()) <= 1.0
    assert np.allclose(np.diag(loaded["similarity"]), 1.0, atol=1e-6, rtol=0.0)
    assert loaded["metadata"]["schema"] == C.SCHEMA
    assert loaded["metadata"]["source_split"] == "train"
    assert loaded["metadata"]["source_sha256"] == (
        "813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790"
    )
    assert loaded["metadata"]["support_min"] == 10
    assert loaded["similarity_sha256"] == (
        target_worker.CONTINUOUS_SIMILARITY_SHA256
    )


def test_continuous_pair_cosine_loss_aligns_target_and_backpropagates() -> None:
    coords = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    left = torch.tensor([0, 0, 1, 2], dtype=torch.long)
    right = torch.tensor([1, 2, 2, 3], dtype=torch.long)
    target = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    loss = target_worker.continuous_pair_cosine_loss(
        coords, left, right, target
    )
    assert float(loss.detach()) == 0.0
    mismatched = target_worker.continuous_pair_cosine_loss(
        coords, left, right, torch.zeros(4)
    )
    assert float(mismatched.detach()) > 0.0
    mismatched.backward()
    assert coords.grad is not None
    assert float(coords.grad.abs().sum()) > 0.0


def test_continuous_relation_training_is_deterministic_and_has_no_ranking_loss() -> None:
    rng = np.random.default_rng(0)
    views = [
        rng.normal(size=(8, 32)).astype(np.float32) for _ in range(3)
    ]
    valids = [np.ones(8, dtype=bool) for _ in range(3)]
    item_ids = np.arange(8, dtype=np.int64)
    base = rng.normal(size=(8, 8)).astype(np.float32)
    similarity = 0.5 * (base + base.T)
    np.fill_diagonal(similarity, 1.0)
    similarity = np.clip(similarity, 0.0, 1.0).astype(np.float32)
    kwargs = dict(
        relation_item_ids=item_ids,
        similarity=similarity,
        epochs=2,
        batch_size=2,
        event_count=4,
        lr=1e-3,
        weight_decay=1e-4,
        seed=42,
        relation_seed=42,
        device="cpu",
        pair_samples=32,
    )
    first = target_worker.train_continuous_relation_fusion(
        views, valids, **kwargs
    )
    second = target_worker.train_continuous_relation_fusion(
        views, valids, **kwargs
    )
    assert np.array_equal(
        first["coords"].view(np.uint32), second["coords"].view(np.uint32)
    )
    assert first["coords"].shape == (8, 32)
    assert first["valid"].shape == (8,)
    assert first["fusion_stats"]["updates_per_epoch"] == 2
    assert first["fusion_stats"]["total_updates"] == 4
    assert first["fusion_stats"]["ranking_loss"] is False
    assert first["fusion_stats"]["relation_supervision"] is True
    assert first["fusion_stats"]["relation_sampling_mode"] == "continuous_pair_cosine"
    assert first["fusion_stats"]["candidate_weight_used"] is False
    assert "candidate_weight" not in first
    assert "continuous_supervision" in first
    norms = np.linalg.norm(first["coords"][first["valid"]], axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5, rtol=0.0)


def test_continuous_relation_training_uses_balanced_relation_pools_when_given() -> None:
    rng = np.random.default_rng(3)
    views = [
        rng.normal(size=(8, 32)).astype(np.float32) for _ in range(3)
    ]
    valids = [np.ones(8, dtype=bool) for _ in range(3)]
    item_ids = np.arange(8, dtype=np.int64)
    similarity = np.eye(8, dtype=np.float32)
    pools = {
        level: {
            name: (
                np.asarray([0, 1, 2, 3], dtype=np.int64),
                np.asarray([1, 2, 3, 4], dtype=np.int64),
            )
            for name in ("fine", "coarse", "inter")
        }
        for level in (1, 2)
    }
    kwargs = dict(
        relation_item_ids=item_ids,
        similarity=similarity,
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
    first = target_worker.train_continuous_relation_fusion(
        views, valids, **kwargs
    )
    second = target_worker.train_continuous_relation_fusion(
        views, valids, **kwargs
    )
    assert np.array_equal(
        first["coords"].view(np.uint32), second["coords"].view(np.uint32)
    )
    assert first["fusion_stats"]["relation_sampling_mode"] == (
        "continuous_pair_cosine_pools"
    )
    assert first["fusion_stats"]["relation_pair_samples_per_class_per_level"] == 512
    assert first["continuous_supervision"]["sampling_mode"] == (
        "continuous_pair_cosine_pools"
    )
    assert first["continuous_supervision"]["sampled_pairs_per_update"] == (
        2 * 3 * min(512, 4)
    )
