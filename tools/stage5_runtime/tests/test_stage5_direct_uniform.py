from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch

from tools.research.motif_view_contract import (
    array_fingerprint,
    save_npz_deterministic,
    write_views_contract,
)
from tools.stage5_runtime import service, target_worker

ROOT = Path(__file__).resolve().parents[3]


def _synthetic_inputs():
    n, d = 6, 32
    p4 = np.zeros((n, d), dtype=np.float32)
    k13 = np.zeros((n, d), dtype=np.float32)
    c4 = np.zeros((n, d), dtype=np.float32)
    # row 0: all three views, different magnitudes
    p4[0, 0] = 2.0
    k13[0, 1] = -4.0
    c4[0, 2] = 8.0
    # row 1: two views
    p4[1, 3] = 1.0
    c4[1, 4] = 2.0
    # row 2: single view
    k13[2, 5] = 3.0
    # row 3: no available views; raw values must be ignored
    p4[3, 0] = 5.0
    k13[3, 1] = 6.0
    c4[3, 2] = 7.0
    # row 4: all valid views are zero vectors (epsilon semantics)
    # row 5: cancellation of two unit views (P4 + K1,3)
    p4[5, 0] = 1.0
    k13[5, 0] = -1.0
    masks = [
        np.array([True, True, False, False, True, True]),
        np.array([True, False, True, False, True, True]),
        np.array([True, True, False, False, True, False]),
    ]
    raw = [p4, k13, c4]
    return raw, masks


def _manual_reference(raw, masks):
    out = np.zeros((raw[0].shape[0], raw[0].shape[1]), dtype=np.float64)
    valid = np.zeros(raw[0].shape[0], dtype=bool)
    for row in range(raw[0].shape[0]):
        acc = np.zeros(raw[0].shape[1], dtype=np.float64)
        count = 0
        for view, mask in zip(raw, masks):
            if not bool(mask[row]):
                continue
            x = view[row].astype(np.float64)
            norm = max(float(np.linalg.norm(x)), 1e-12)
            acc += x / norm
            count += 1
        if count:
            valid[row] = True
            norm = max(float(np.linalg.norm(acc)), 1e-12)
            out[row] = acc / norm
    return out, valid


def test_g_direct_uniform_spec_registered() -> None:
    assert service.SUPPORTED_SPECS["G_direct_uniform"] == "G_direct_uniform"
    assert target_worker.SUPPORTED_SPECS["G_direct_uniform"] == "G_direct_uniform"
    assert service._normalize_spec("G_direct_uniform") == (
        "G_direct_uniform",
        "G_direct_uniform",
    )
    cfg = target_worker.continuous_spec_view_config("G_direct_uniform")
    assert cfg["direct_uniform"] is True
    assert cfg["structural_training"] is False
    assert cfg["view_names"] == ("P4", "K1,3", "C4")


def test_direct_uniform_manual_reference_masks_zero_cancellation() -> None:
    raw, masks = _synthetic_inputs()
    with mock.patch.object(torch.nn.Linear, "__init__", side_effect=AssertionError("no module")):
        with mock.patch.object(torch.optim.Optimizer, "step", side_effect=AssertionError("no optimizer")):
            with mock.patch.object(torch.optim.Optimizer, "zero_grad", side_effect=AssertionError("no optimizer")):
                result = target_worker.direct_uniform_fusion(raw, masks)

    coords = np.asarray(result["coords"])
    valid = np.asarray(result["valid"], dtype=bool)
    ref, ref_valid = _manual_reference(raw, masks)
    assert coords.shape == (6, 32)
    assert coords.dtype == np.float32
    assert valid.dtype == bool
    assert np.array_equal(valid, ref_valid)
    assert np.isfinite(coords).all()
    assert np.allclose(coords, ref.astype(np.float32), atol=1e-6, rtol=0.0)
    assert np.all(coords[~valid] == 0.0)
    # rows 0,1,2,4,5 valid; row 3 invalid
    norms = np.linalg.norm(coords[valid], axis=1)
    assert np.all(norms <= 1.0 + 1e-5)
    # rows 4 and 5 have zero pre-fused vectors; existing epsilon semantics keep them finite/valid
    assert valid[4] and valid[5]
    assert np.all(coords[4] == 0.0)
    assert np.all(coords[5] == 0.0)
    fs = result["fusion_stats"]
    assert fs["learnable_parameter_count"] == 0
    assert fs["projection_count"] == 0
    assert fs["training_steps"] == 0
    assert fs["optimizer_steps"] == 0
    assert fs["direct_uniform"] is True
    assert fs["relation_supervision_used"] is False
    assert fs["normalization_epsilon"] == 1e-12
    assert fs["available_pattern_counts"]["P4+K1,3+C4"] == 2
    assert fs["available_pattern_counts"]["P4+C4"] == 1
    assert fs["available_pattern_counts"]["P4+K1,3"] == 1
    assert fs["available_pattern_counts"]["K1,3"] == 1
    assert fs["available_pattern_counts"]["none"] == 1
    assert fs["near_zero_fused_valid_rows"] == 2
    assert fs["cancellation_valid_rows"] == 1
    assert fs["zero_norm_input_rows"] == 3


def _synthetic_repo(base: Path):
    repo = base / "repo"
    cache = repo / "results/research/rq2_motif_predictive_value/rq2_dataset_cache.npz"
    metadata_path = cache.with_name("rq2_dataset_metadata.json")
    cache.parent.mkdir(parents=True)
    raw, masks = _synthetic_inputs()
    arrays = {
        "view_p4": raw[0],
        "valid_p4": masks[0].astype(np.uint8),
        "view_k13": raw[1],
        "valid_k13": masks[1].astype(np.uint8),
        "view_c4": raw[2],
        "valid_c4": masks[2].astype(np.uint8),
        "view_full": raw[0].copy(),
        "valid_full": masks[0].astype(np.uint8),
        "catalog_ids": np.arange(6, dtype=np.int64),
    }
    save_npz_deterministic(cache, arrays)
    metadata = {
        "schema": "synthetic.direct_uniform/1",
        "view_dim": 32,
        "catalog_size": 6,
        "train_events": 10,
        "second_order": 0.5,
        "seed": 42,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_views_contract(cache, metadata_path)
    return repo, cache, metadata_path


def test_direct_uniform_target_builder_has_no_relation_or_train_label_reads() -> None:
    base = Path(tempfile.mkdtemp(prefix="_direct_uniform_test_", dir=ROOT / "results/research/issue1207"))
    try:
        repo, cache, metadata = _synthetic_repo(base)
        out = base / "out"
        out.mkdir()
        target_path = out / "target.npz"
        stats_path = out / "stats.json"

        with mock.patch.object(
            target_worker,
            "load_continuous_relation_supervision",
            side_effect=AssertionError("relation supervision must not be loaded"),
        ), mock.patch.object(
            target_worker,
            "_load_train_events",
            side_effect=AssertionError("train labels/events must not be loaded"),
        ):
            result = target_worker.generate_target_from_repo(
                repo,
                cache,
                metadata,
                target_path,
                stats_path,
                spec="G_direct_uniform",
                epochs=None,
                batch_size=None,
                device="cpu",
            )
        assert result["canonical_spec"] == "G_direct_uniform"
        assert Path(target_path).is_file()
        assert Path(stats_path).is_file()
        with np.load(target_path, allow_pickle=False) as z:
            assert z["coords"].shape == (6, 32)
            assert z["valid"].dtype == np.uint8
            assert z["item_ids"].tolist() == list(range(6))
            assert z["fusion_epochs"].item() == 0
            assert z["fusion_batch_size"].item() == 0
        stats = json.loads(Path(stats_path).read_text())
        assert stats["fusion"]["learnable_parameter_count"] == 0
        assert stats["fusion"]["training_steps"] == 0
        assert stats["fusion"]["relation_supervision"] is False
        assert stats["relation_supervision"]["enabled"] is False
        assert stats["relation_supervision"]["target_uses_relation_labels"] is False
        assert stats["candidate_weight_used"] is False

        second_target = out / "target2.npz"
        second_stats = out / "stats2.json"
        with mock.patch.object(
            target_worker,
            "load_continuous_relation_supervision",
            side_effect=AssertionError("relation supervision must not be loaded"),
        ), mock.patch.object(
            target_worker,
            "_load_train_events",
            side_effect=AssertionError("train labels/events must not be loaded"),
        ):
            second = target_worker.generate_target_from_repo(
                repo,
                cache,
                metadata,
                second_target,
                second_stats,
                spec="G_direct_uniform",
                epochs=None,
                batch_size=None,
                device="cpu",
            )
        assert result["target_sha256"] == second["target_sha256"]
        assert result["content_digest"] == second["content_digest"]
        assert result["arrays"] == second["arrays"]
    finally:
        shutil.rmtree(base, ignore_errors=True)
