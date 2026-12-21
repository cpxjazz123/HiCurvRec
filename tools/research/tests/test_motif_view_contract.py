from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tools.research import motif_view_contract as contract


def _cache_arrays() -> dict[str, np.ndarray]:
    return {
        "view_p4": np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        "view_k13": np.asarray([[0.5, 0.5], [0.25, 0.75]], dtype=np.float32),
        "view_c4": np.asarray([[0.3, 0.7], [0.7, 0.3]], dtype=np.float32),
        "view_full": np.asarray([[0.4, 0.6], [0.6, 0.4]], dtype=np.float32),
        "valid_p4": np.asarray([1, 1], dtype=np.uint8),
        "valid_k13": np.asarray([1, 1], dtype=np.uint8),
        "valid_c4": np.asarray([1, 1], dtype=np.uint8),
        "valid_full": np.asarray([1, 1], dtype=np.uint8),
        "catalog_ids": np.asarray([0, 1], dtype=np.int64),
        "train_anchors": np.asarray([0], dtype=np.int64),
        "train_targets": np.asarray([1], dtype=np.int64),
        "valid_anchors": np.asarray([0], dtype=np.int64),
        "valid_targets": np.asarray([1], dtype=np.int64),
        "test_anchors": np.asarray([0], dtype=np.int64),
        "test_targets": np.asarray([1], dtype=np.int64),
    }


def _write_canonical(tmp_path: Path) -> tuple[Path, Path]:
    cache_path = tmp_path / "cache.npz"
    np.savez(cache_path, **_cache_arrays())
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps({"schema": "test", "train_sha256": "abc"}, indent=2),
        encoding="utf-8",
    )
    contract.write_views_contract(cache_path, metadata_path)
    return cache_path, metadata_path


def test_canonical_contract_loads_exactly_and_records_all_arrays(tmp_path: Path) -> None:
    cache_path, metadata_path = _write_canonical(tmp_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["train_sha256"] == "abc"
    recorded = metadata["canonical_views"]
    assert recorded["schema"] == contract.SCHEMA
    assert recorded["exact_bitwise_required"] is True
    assert recorded["tolerance"] is None
    assert set(recorded["arrays"]) == set(_cache_arrays())
    for name, expected in _cache_arrays().items():
        assert recorded["arrays"][name]["shape"] == list(expected.shape)
        assert recorded["arrays"][name]["dtype"] == expected.dtype.str
        assert recorded["arrays"][name]["sha256"]

    views, valids = contract.load_canonical_motif_views(cache_path, metadata_path)
    assert set(views) == {"P4", "K1,3", "C4", "full_graph"}
    assert set(valids) == {"P4", "K1,3", "C4", "full_graph"}
    with np.load(cache_path, allow_pickle=False) as cached:
        assert np.array_equal(views["P4"], cached["view_p4"])
        assert np.array_equal(views["K1,3"], cached["view_k13"])
        assert np.array_equal(views["C4"], cached["view_c4"])
        assert np.array_equal(views["full_graph"], cached["view_full"])
        assert np.array_equal(valids["C4"], cached["valid_c4"].astype(bool))


def test_one_ulp_view_change_is_rejected(tmp_path: Path) -> None:
    cache_path, metadata_path = _write_canonical(tmp_path)
    arrays = _cache_arrays()
    flat = arrays["view_p4"].reshape(-1)
    flat[0] = np.nextafter(flat[0], np.float32(np.inf))
    np.savez(cache_path, **arrays)

    with pytest.raises(RuntimeError, match="canonical views|mismatch|sha256"):
        contract.load_canonical_motif_views(cache_path, metadata_path)


def test_missing_metadata_contract_fails_closed(tmp_path: Path) -> None:
    cache_path, _ = _write_canonical(tmp_path)
    empty_path = tmp_path / "empty.json"
    empty_path.write_text("{}", encoding="utf-8")
    with pytest.raises((RuntimeError, ValueError, FileNotFoundError)):
        contract.load_canonical_motif_views(cache_path, empty_path)


def test_legacy_load_views_rejects_one_ulp_perturbation(tmp_path: Path) -> None:
    from tools.research.rq3_revision_run_group import load_views

    cache_path, metadata_path = _write_canonical(tmp_path)
    views, valids = load_views(cache_path, metadata_path)
    assert set(views) == {"P4", "K1,3", "C4", "full_graph"}
    assert int(valids["P4"].sum()) == 2
    arrays = _cache_arrays()
    flat = arrays["view_p4"].reshape(-1)
    flat[0] = np.nextafter(flat[0], np.float32(np.inf))
    np.savez(cache_path, **arrays)
    with pytest.raises(RuntimeError):
        load_views(cache_path, metadata_path)


def test_deterministic_environment_contract_values() -> None:
    assert contract.DETERMINISTIC_ENV["OMP_NUM_THREADS"] == "1"
    assert contract.DETERMINISTIC_ENV["MKL_NUM_THREADS"] == "1"
    assert contract.DETERMINISTIC_ENV["OPENBLAS_NUM_THREADS"] == "1"
    assert contract.DETERMINISTIC_ENV["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    assert contract.DETERMINISTIC_ENV["PYTHONHASHSEED"] == "42"
