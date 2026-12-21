#!/usr/bin/env python3
"""Deterministic target-coordinate worker for the Stage5 MCP server.

The worker runs in a pinned single-thread deterministic environment, verifies
the exact canonical view cache contract, trains the MotifGraphSID v3 fusion
target with fixed source constants, and serializes the resulting target NPZ
with deterministic ZIP metadata.  It never uses a tolerance to accept a view
cache mismatch.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from tools.research.motif_view_contract import (  # noqa: E402
    DETERMINISTIC_ENV,
    array_fingerprint,
    pin_deterministic_environment,
    save_npz_deterministic,
    sha256_file,
    verify_views_contract,
)

pin_deterministic_environment()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

_V3_TREE = _REPO / "stage2_RQ-VAE" / "TIGER_2018_motifgraphsid_v3_rq"
if str(_V3_TREE) not in sys.path:
    sys.path.insert(0, str(_V3_TREE))
import motifgraphsid as M  # noqa: E402

VIEW_DIM = int(M.VIEW_DIM)
SUPPORTED_SPECS = {"A": "A", "v3": "A"}


def _write_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )




def _load_train_events(repo: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_path = (
        Path(repo) / "results/stage0_build_parquet_2018/train.parquet"
    )
    if not train_path.is_file():
        raise FileNotFoundError(f"Stage5: training parquet missing: {train_path}")
    frame = pd.read_parquet(train_path)
    last = frame.groupby("user", sort=False).tail(1)
    catalog_set = {int(x) for x in frame["target"].unique()}
    anchors: list[int] = []
    targets: list[int] = []
    for history, target in zip(last["history"], last["target"]):
        sequence = [int(item) for item in history]
        if not sequence:
            raise ValueError("Stage5: last training row has an empty history")
        catalog_set.update(sequence)
        anchors.append(sequence[-1])
        targets.append(int(target))
    return (
        np.asarray(anchors, dtype=np.int64),
        np.asarray(targets, dtype=np.int64),
        np.asarray(sorted(catalog_set), dtype=np.int64),
    )


def _view_adapter(views: dict, valids: dict) -> tuple[list, list]:
    ordered_views: list[np.ndarray] = []
    ordered_masks: list[np.ndarray] = []
    for name in M.MOTIF_NAMES:
        if name not in views or name not in valids:
            raise RuntimeError(f"Stage5: canonical views lack motif {name}")
        view = np.asarray(views[name], dtype=np.float32)
        mask = np.asarray(valids[name], dtype=bool)
        if view.ndim != 2 or view.shape[1] != VIEW_DIM:
            raise RuntimeError(
                f"Stage5: view {name} must have shape (N, {VIEW_DIM}), got {view.shape}"
            )
        if mask.shape != (view.shape[0],):
            raise RuntimeError(
                f"Stage5: valid mask for {name} has shape {mask.shape}"
            )
        ordered_views.append(view)
        ordered_masks.append(mask)
    return ordered_views, ordered_masks


def generate_target_from_repo(
    repo: Path,
    cache_path: Path,
    metadata_path: Path,
    target_path: Path,
    stats_path: Path,
    *,
    spec: str = "A",
    epochs: int | None = None,
    batch_size: int | None = None,
    device: str | None = None,
    lr: float | None = None,
    weight_decay: float | None = None,
) -> dict:
    """Build one canonical target artifact from an exact-hash view cache."""
    spec = str(spec or "A")
    if spec not in SUPPORTED_SPECS:
        raise ValueError(
            f"Stage5: unsupported target spec {spec!r}; supported={sorted(SUPPORTED_SPECS)}"
        )
    canonical_spec = SUPPORTED_SPECS[spec]
    repo = Path(repo)
    cache_path = Path(cache_path)
    metadata_path = Path(metadata_path)
    target_path = Path(target_path)
    stats_path = Path(stats_path)

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise RuntimeError(f"Stage5: metadata must be a JSON object: {metadata_path}")
    expected_view_dim = metadata.get("view_dim")
    if expected_view_dim is not None and int(expected_view_dim) != VIEW_DIM:
        raise RuntimeError(
            f"Stage5: metadata view_dim={expected_view_dim} disagrees with {VIEW_DIM}"
        )
    train_path = repo / "results/stage0_build_parquet_2018/train.parquet"
    expected_train_sha = metadata.get("train_sha256")
    if expected_train_sha and sha256_file(train_path) != str(expected_train_sha):
        raise RuntimeError(
            "Stage5: train.parquet sha256 disagrees with canonical metadata"
        )

    arrays, contract = verify_views_contract(cache_path, metadata_path)
    views = {
        "P4": np.asarray(arrays["view_p4"], dtype=np.float32),
        "K1,3": np.asarray(arrays["view_k13"], dtype=np.float32),
        "C4": np.asarray(arrays["view_c4"], dtype=np.float32),
    }
    valids = {
        "P4": np.asarray(arrays["valid_p4"], dtype=bool),
        "K1,3": np.asarray(arrays["valid_k13"], dtype=bool),
        "C4": np.asarray(arrays["valid_c4"], dtype=bool),
    }
    view_list, mask_list = _view_adapter(views, valids)
    anchor_ids, target_ids, catalog_ids = _load_train_events(repo)
    if int(anchor_ids.min(initial=0)) < 0:
        raise RuntimeError("Stage5: negative anchor id")
    item_count = int(view_list[0].shape[0])
    if (
        anchor_ids.size
        and max(int(anchor_ids.max()), int(target_ids.max())) >= item_count
    ):
        raise RuntimeError("Stage5: event item id outside canonical view item range")
    expected_catalog = metadata.get("catalog_size")
    if expected_catalog is not None and int(expected_catalog) != int(len(catalog_ids)):
        raise RuntimeError(
            "Stage5: catalog_size disagrees with canonical metadata: "
            f"{len(catalog_ids)} != {expected_catalog}"
        )

    epochs_value = int(M.FUSION_EPOCHS if epochs is None else epochs)
    batch_value = int(M.FUSION_BATCH_SIZE if batch_size is None else batch_size)
    lr_value = float(M.FUSION_LR if lr is None else lr)
    weight_decay_value = float(
        M.FUSION_WEIGHT_DECAY if weight_decay is None else weight_decay
    )
    device_value = str(
        device
        if device is not None
        else ("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    if epochs_value <= 0 or batch_value <= 0:
        raise ValueError("Stage5: epochs and batch_size must be positive")

    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(int(M.SEED))
    np.random.seed(int(M.SEED))
    if device_value.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(M.SEED))

    fusion, candidates, fusion_stats = M.train_view_fusion(
        view_list,
        mask_list,
        anchor_ids=anchor_ids,
        target_ids=target_ids,
        catalog_ids=catalog_ids,
        epochs=epochs_value,
        batch_size=batch_value,
        lr=lr_value,
        weight_decay=weight_decay_value,
        seed=int(M.SEED),
        device=device_value,
        log_every=0,
    )
    with torch.no_grad():
        views_t = [
            torch.as_tensor(view, dtype=torch.float32, device=device_value)
            for view in view_list
        ]
        masks_t = [
            torch.as_tensor(mask, dtype=torch.bool, device=device_value)
            for mask in mask_list
        ]
        fused, item_valid = fusion(views_t, masks_t)
        coords = fused.detach().cpu().numpy().astype(np.float32)
        valid = item_valid.detach().cpu().numpy().astype(bool)
    coords[~valid] = 0.0
    candidate_weight = candidates.weight.detach().cpu().numpy().astype(np.float32)
    if not np.isfinite(coords).all() or not np.isfinite(candidate_weight).all():
        raise RuntimeError("Stage5: non-finite target coordinates/candidates")
    if not valid.any():
        raise RuntimeError("Stage5: target has no valid item")
    valid_norms = np.linalg.norm(coords[valid], axis=1)
    if not np.isfinite(valid_norms).all() or (valid_norms <= 1e-12).any():
        raise RuntimeError("Stage5: invalid fused target norm")

    item_ids = np.arange(item_count, dtype=np.int64)
    header = {
        "graph_sha256": M.GRAPH_SHA256,
        "train_sha256": M.TRAIN_SHA256,
        "items_sha256": M.ITEMS_SHA256,
        "embedding_sha256": M.EMBEDDING_SHA256,
        "seed": int(M.SEED),
        "coord_dim": int(M.COORD_DIM),
        "second_order": float(M.SECOND_ORDER),
        "fusion_epochs": int(epochs_value),
        "fusion_batch_size": int(batch_value),
        "event_count": int(len(anchor_ids)),
        "catalog_size": int(len(catalog_ids)),
    }
    digest = M.compute_target_digest(
        coords, valid.astype(np.uint8), item_ids, header
    )
    arrays_out = {
        "coords": coords.astype(np.float32),
        "valid": valid.astype(np.uint8),
        "item_ids": item_ids,
        "content_digest": np.array(digest),
        "candidate_weight": candidate_weight.astype(np.float32),
        "graph_sha256": np.array(M.GRAPH_SHA256),
        "train_sha256": np.array(M.TRAIN_SHA256),
        "items_sha256": np.array(M.ITEMS_SHA256),
        "embedding_sha256": np.array(M.EMBEDDING_SHA256),
        "seed": np.array(int(M.SEED), dtype=np.int64),
        "coord_dim": np.array(int(M.COORD_DIM), dtype=np.int64),
        "second_order": np.array(float(M.SECOND_ORDER), dtype=np.float64),
        "fusion_epochs": np.array(int(epochs_value), dtype=np.int64),
        "fusion_batch_size": np.array(int(batch_value), dtype=np.int64),
        "event_count": np.array(int(len(anchor_ids)), dtype=np.int64),
        "catalog_size": np.array(int(len(catalog_ids)), dtype=np.int64),
        "curvature": np.array(1.0, dtype=np.float64),
        "temperature": np.array(1.0, dtype=np.float64),
        "geometry": np.array("euclidean"),
        "relation_supervision": np.array(False),
    }
    save_npz_deterministic(target_path, arrays_out)
    valid_coords = coords[valid]
    norms = np.linalg.norm(valid_coords, axis=1)
    covariance = np.cov(valid_coords, rowvar=False, bias=True)
    eigenvalues = np.maximum(np.linalg.eigvalsh(covariance)[::-1], 0.0)
    eigenvalue_sum = max(float(eigenvalues.sum()), 1e-30)
    effective_rank = float(
        (eigenvalues.sum() ** 2)
        / max(float((eigenvalues ** 2).sum()), 1e-30)
    )
    coordinates = {
        "norm_mean": float(norms.mean()),
        "norm_std": float(norms.std()),
        "norm_min": float(norms.min()),
        "norm_max": float(norms.max()),
        "mean_pairwise_cos": float(
            np.linalg.norm(valid_coords.mean(axis=0)) ** 2
            / max(float(np.mean(norms ** 2)), 1e-30)
        ),
        "effective_rank": effective_rank,
        "top1_variance_fraction": float(eigenvalues[0] / eigenvalue_sum),
    }
    stats = {
        "schema": "genrec.stage5.target_stats/1",
        "spec": spec,
        "canonical_spec": canonical_spec,
        "target_path": str(target_path),
        "content_digest": digest,
        "header": header,
        "fusion": fusion_stats,
        "coordinates": coordinates,
        "coverage": float(valid.mean()),
        "device": device_value,
        "lr": lr_value,
        "weight_decay": weight_decay_value,
        "candidate_weight_decay": float(M.CANDIDATE_WEIGHT_DECAY),
        "canonical_views_contract": {
            "schema": contract["schema"],
            "cache_path": contract.get("cache_path"),
            "cache_file_sha256": contract.get("cache_file_sha256"),
            "view_sha256": {
                key: contract["arrays"][key]["sha256"]
                for key in ("view_p4", "view_k13", "view_c4")
            },
        },
    }
    _write_json(stats_path, stats)
    return {
        "schema": "genrec.stage5.target_build/1",
        "spec": spec,
        "canonical_spec": canonical_spec,
        "target_path": str(target_path),
        "stats_path": str(stats_path),
        "target_sha256": sha256_file(target_path),
        "content_digest": digest,
        "header": header,
        "arrays": {
            key: array_fingerprint(value) for key, value in arrays_out.items()
        },
        "canonical_views": contract,
        "fusion": fusion_stats,
        "coordinates": coordinates,
        "coverage": float(valid.mean()),
        "device": device_value,
        "deterministic_env": dict(DETERMINISTIC_ENV),
    }


def verify_target_payload(payload: dict) -> dict:
    target_path = Path(payload["target_path"])
    stats_path = Path(payload["stats_path"])
    manifest_path = Path(payload["manifest_path"])
    if not target_path.is_file():
        raise FileNotFoundError(f"Stage5: target missing: {target_path}")
    if not stats_path.is_file():
        raise FileNotFoundError(f"Stage5: stats missing: {stats_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Stage5: manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema") != "genrec.stage5.target_manifest/1":
        raise RuntimeError("Stage5: invalid target manifest schema")
    cache_path = payload.get("cache_path")
    metadata_path = payload.get("metadata_path")
    if cache_path and metadata_path:
        _arrays, current_contract = verify_views_contract(
            Path(cache_path), Path(metadata_path)
        )
        if current_contract != manifest.get("canonical_views"):
            raise RuntimeError(
                "Stage5: manifest canonical_views contract disagrees with current cache"
            )
    target_sha = sha256_file(target_path)
    if target_sha != manifest["target"]["sha256"]:
        raise RuntimeError(
            "Stage5: target file sha256 mismatch: "
            f"expected={manifest['target']['sha256']} actual={target_sha}"
        )
    stats_sha = sha256_file(stats_path)
    if stats_sha != manifest["stats"]["sha256"]:
        raise RuntimeError(
            "Stage5: stats file sha256 mismatch: "
            f"expected={manifest['stats']['sha256']} actual={stats_sha}"
        )
    expected_arrays = manifest["target"]["arrays"]
    with np.load(target_path, allow_pickle=False) as loaded:
        actual_keys = set(loaded.files)
        if actual_keys != set(expected_arrays):
            raise RuntimeError(
                "Stage5: target array set mismatch: "
                f"expected={sorted(expected_arrays)} actual={sorted(actual_keys)}"
            )
        actual_arrays = {
            key: array_fingerprint(loaded[key]) for key in sorted(actual_keys)
        }
        if actual_arrays != expected_arrays:
            raise RuntimeError("Stage5: target array fingerprints mismatch")
        coords = np.asarray(loaded["coords"], dtype=np.float32)
        valid = np.asarray(loaded["valid"], dtype=np.uint8)
        item_ids = np.asarray(loaded["item_ids"], dtype=np.int64)
        embedded_digest = str(np.asarray(loaded["content_digest"]).item())
    header = manifest["target"].get("header")
    if not isinstance(header, dict):
        raise RuntimeError("Stage5: manifest target header missing")
    recomputed_digest = M.compute_target_digest(coords, valid, item_ids, header)
    if recomputed_digest != embedded_digest:
        raise RuntimeError(
            "Stage5: target content_digest mismatch: "
            f"embedded={embedded_digest} recomputed={recomputed_digest}"
        )
    if recomputed_digest != manifest["target"].get("content_digest"):
        raise RuntimeError("Stage5: manifest content_digest mismatch")
    return {
        "schema": "genrec.stage5.target_verify/1",
        "verified": True,
        "target_path": str(target_path),
        "manifest_path": str(manifest_path),
        "target_sha256": target_sha,
        "stats_sha256": stats_sha,
        "content_digest": recomputed_digest,
        "arrays": actual_arrays,
    }


def compare_targets_payload(payload: dict) -> dict:
    left_path = Path(payload["left"])
    right_path = Path(payload["right"])
    for label, path in (("left", left_path), ("right", right_path)):
        if not path.is_file():
            raise FileNotFoundError(f"Stage5: {label} target missing: {path}")
    required = ("coords", "valid", "item_ids")
    keys: dict[str, dict] = {}
    with np.load(left_path, allow_pickle=False) as left, np.load(
        right_path, allow_pickle=False
    ) as right:
        for key in required:
            if key not in left.files or key not in right.files:
                raise RuntimeError(f"Stage5: target lacks required array {key}")
            left_array = np.asarray(left[key])
            right_array = np.asarray(right[key])
            same_dtype = left_array.dtype == right_array.dtype
            same_shape = left_array.shape == right_array.shape
            byte_equal = bool(
                same_dtype
                and same_shape
                and np.ascontiguousarray(left_array).tobytes()
                == np.ascontiguousarray(right_array).tobytes()
            )
            entry = {
                "exact_equal": byte_equal,
                "same_dtype": bool(same_dtype),
                "same_shape": bool(same_shape),
                "left_shape": list(left_array.shape),
                "right_shape": list(right_array.shape),
                "left_dtype": left_array.dtype.str,
                "right_dtype": right_array.dtype.str,
            }
            if key == "coords" and same_shape and same_dtype:
                delta = np.abs(
                    left_array.astype(np.float64) - right_array.astype(np.float64)
                )
                entry["different_elements"] = int((left_array != right_array).sum())
                entry["max_abs_diff"] = float(delta.max(initial=0.0))
            keys[key] = entry
        left_digest = (
            str(np.asarray(left["content_digest"]).item())
            if "content_digest" in left.files
            else None
        )
        right_digest = (
            str(np.asarray(right["content_digest"]).item())
            if "content_digest" in right.files
            else None
        )
    bitwise_equal = all(item["exact_equal"] for item in keys.values())
    return {
        "schema": "genrec.stage5.target_compare/1",
        "left": str(left_path),
        "right": str(right_path),
        "left_sha256": sha256_file(left_path),
        "right_sha256": sha256_file(right_path),
        "left_content_digest": left_digest,
        "right_content_digest": right_digest,
        "content_digest_equal": bool(
            left_digest is not None and left_digest == right_digest
        ),
        "bitwise_equal": bool(bitwise_equal),
        "keys": keys,
    }


def canonical_views_payload(payload: dict) -> dict:
    cache_path = Path(payload["cache_path"])
    metadata_path = Path(payload["metadata_path"])
    _arrays, contract = verify_views_contract(cache_path, metadata_path)
    return {
        **contract,
        "schema": "genrec.stage5.canonical_views/1",
        "verified": True,
        "cache_path": str(cache_path),
        "metadata_path": str(metadata_path),
    }


def build_payload(payload: dict) -> dict:
    return generate_target_from_repo(
        Path(payload["repo"]),
        Path(payload["cache_path"]),
        Path(payload["metadata_path"]),
        Path(payload["target_path"]),
        Path(payload["stats_path"]),
        spec=str(payload.get("spec") or "A"),
    )


def main() -> None:
    try:
        request = json.loads(sys.stdin.read())
        command = request.get("command")
        payload = request.get("payload") or {}
        if command == "build":
            result = build_payload(payload)
        elif command == "verify":
            result = verify_target_payload(payload)
        elif command == "compare":
            result = compare_targets_payload(payload)
        elif command == "canonical_views":
            result = canonical_views_payload(payload)
        else:
            raise ValueError(f"unknown Stage5 worker command: {command!r}")
        sys.stdout.write(json.dumps(result, ensure_ascii=False, default=str) + "\n")
        sys.stdout.flush()
    except Exception as exc:
        sys.stderr.write(f"{type(exc).__name__}: {exc}\n")
        sys.stderr.flush()
        raise


if __name__ == "__main__":
    main()
