#!/usr/bin/env python3
"""Redesigned RQ2 multigranularity structure-representation experiment.

Four matched groups over identical three-motif inputs, ViewFusion architecture,
32-d unit-norm fused representation, next-item events, catalog, optimizer and
seed:
  A: Euclidean  + next-item ranking only
  B: Hyperbolic + next-item ranking only
  C: Euclidean  + next-item ranking + multigranularity relation supervision
  D: Hyperbolic + next-item ranking + multigranularity relation supervision

Relation supervision labels are built exclusively from training interactions
(exact JSD next-item probability hierarchy from Experiment 1). Evaluation uses
independent held-out valid/test interaction hierarchies and reports the original
Experiment-2 geometry diagnostics plus next-item ranking performance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import cdist

from tools.research.rq3_revision_geometry import (
    DEFAULT_MAX_NORM,
    ControlledViewFusion,
    M,
    REPO,
    apply_norm_control,
    curvature_distance,
)

OUT_DIR = REPO / "results/research/rq3_round148_geometry"
RADIAL_MAX_NORM = float(DEFAULT_MAX_NORM)
RADIAL_INIT_RADIUS = 1.0
RADIAL_INIT_PARAM = float(
    np.log(RADIAL_INIT_RADIUS / (RADIAL_MAX_NORM - RADIAL_INIT_RADIUS))
)
RELATION_DATA_DIR = REPO / "results/research/rq2_multigranularity_geometry"
TARGET_DIR = OUT_DIR / "targets"
LOGS_DIR = OUT_DIR / "logs"
TRAIN_PATH = REPO / "results/stage0_build_parquet_2018/train.parquet"
VALID_PATH = REPO / "results/stage0_build_parquet_2018/valid.parquet"
TEST_PATH = REPO / "results/stage0_build_parquet_2018/test.parquet"
CACHE_PATH = (
    REPO / "results/research/rq2_motif_predictive_value/rq2_dataset_cache.npz"
)
P0_CLUSTER_PATH = REPO / "results/research/rq3_revision/p0_clusters.npz"

SUPPORT_MIN = 10
DISTANCE_THRESHOLDS = (0.83, 0.828, 0.825, 0.82, 0.81, 0.80)
CURVATURE = 1.0
DIM = 32
EPOCHS = int(M.FUSION_EPOCHS)
BATCH_SIZE = int(M.FUSION_BATCH_SIZE)
LR = float(M.FUSION_LR)
WEIGHT_DECAY = float(M.FUSION_WEIGHT_DECAY)
CANDIDATE_WEIGHT_DECAY = float(M.CANDIDATE_WEIGHT_DECAY)
SEED = int(M.SEED)
NO_SELF_LOGIT = -1.0e9
CALIBRATION_ANCHORS = 512
EFFECTIVE_RANK_EPS = 1e-30

RELATION_LOSS_WEIGHT = 1.0
ISOTROPY_WEIGHT = 1.0
RADIAL_ANCHOR_WEIGHT = 1.0
RELATION_PAIR_SAMPLES = 512
LOG_RATIO_EPS = 1e-6
SUPERVISION_POOL_SIZE = 32768
RELATION_RNG_SEED = 42
LEVELS = (1, 2, 3, 4, 5)
RELATION_CLASSES = ("fine", "coarse", "inter")
GEOMETRY_ONLY = ("euclidean", "hyperbolic")

GROUP_SPECS = {
    "A": {
        "space": "euclidean",
        "relation_supervision": False,
        "fuse_normalize": True,
        "label": "A: Euclidean + next-item ranking",
    },
    "B": {
        "space": "hyperbolic",
        "relation_supervision": False,
        "fuse_normalize": True,
        "label": "B: Hyperbolic + next-item ranking",
    },
    "C": {
        "space": "euclidean",
        "relation_supervision": True,
        "fuse_normalize": True,
        "label": "C: Euclidean + next-item ranking + multigranularity relation",
    },
    "D": {
        "space": "hyperbolic",
        "relation_supervision": True,
        "fuse_normalize": True,
        "label": "D: Hyperbolic + next-item ranking + multigranularity relation",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def isotropic_second_moment_loss(coords: torch.Tensor) -> torch.Tensor:
    """Spectral isotropy penalty on unit tangent rows.

    For ``coords`` of shape [N, D] the normalized second moment
    ``C = Z^T Z / N`` equals ``I / D`` for an isotropic tight frame.
    Returns ``D * ||C - I / D||_F^2``.
    """
    if coords.ndim != 2:
        raise ValueError("coordinates must be 2-D")
    n_items, dim = coords.shape
    if n_items == 0 or dim < 2:
        raise ValueError("need non-empty coordinates with dim >= 2")
    gram = coords.t() @ coords / float(n_items)
    target = torch.eye(dim, device=coords.device, dtype=coords.dtype) / float(dim)
    return float(dim) * (gram - target).square().sum()


def radial_scale_from_param(
    radial_param: torch.Tensor,
    *,
    max_norm: float = RADIAL_MAX_NORM,
) -> torch.Tensor:
    """Map unconstrained radial logits to positive bounded norms."""
    if float(max_norm) <= 0.0:
        raise ValueError("max_norm must be positive")
    return float(max_norm) * torch.sigmoid(radial_param)


def radial_anchor_loss(
    radial_param: torch.Tensor,
    valid: torch.Tensor,
    *,
    max_norm: float = RADIAL_MAX_NORM,
) -> torch.Tensor:
    """Penalize log-radial deviation from unit radius on valid items.

    Returns mean over valid items of ``(log r_i)^2`` where
    ``r_i = max_norm * sigmoid(radial_param_i)``. Invalid rows are ignored.
    """
    if radial_param.ndim != 2 or radial_param.shape[1] != 1:
        raise ValueError("radial_param must be [N, 1]")
    if valid.shape != (radial_param.shape[0],):
        raise ValueError("valid mask shape mismatch")
    scales = radial_scale_from_param(
        radial_param, max_norm=max_norm
    ).squeeze(-1)
    keep = valid.to(dtype=torch.bool)
    if not bool(keep.any()):
        raise ValueError("radial anchor requires at least one valid item")
    log_scales = torch.log(scales[keep])
    return log_scales.square().mean()


def decoupled_tangent_coordinates(
    directions: torch.Tensor,
    radial_param: torch.Tensor,
    valid: torch.Tensor,
    *,
    max_norm: float = RADIAL_MAX_NORM,
) -> torch.Tensor:
    """Build z_i = r_i * u_i with bounded learned radii and zero invalid rows."""
    if directions.ndim != 2:
        raise ValueError("directions must be 2-D")
    if radial_param.ndim != 2 or radial_param.shape[1] != 1:
        raise ValueError("radial_param must be [N, 1]")
    if radial_param.shape[0] != directions.shape[0]:
        raise ValueError("radial_param item count mismatch")
    if valid.shape != (directions.shape[0],):
        raise ValueError("valid mask shape mismatch")
    scales = radial_scale_from_param(radial_param, max_norm=max_norm)
    coords = directions * scales
    keep = valid.to(dtype=torch.bool).unsqueeze(-1)
    return torch.where(keep, coords, torch.zeros_like(coords))


def paired_geometry_distance(
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    space: str,
    curvature: float = CURVATURE,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Paired distances for [N, D] tensors in the selected geometry."""
    if left.ndim != 2 or right.ndim != 2:
        raise ValueError("paired geometry inputs must be 2-D")
    if left.shape != right.shape:
        raise ValueError("paired geometry inputs must have identical shape")
    space = str(space)
    if space == "euclidean":
        return torch.linalg.vector_norm(left - right, ord=2, dim=-1)
    if space != "hyperbolic":
        raise ValueError("space must be euclidean or hyperbolic")
    if float(curvature) <= 0.0:
        raise ValueError("curvature must be positive")
    left_norm = left.norm(dim=-1)
    right_norm = right.norm(dim=-1)
    denominator = (left_norm * right_norm).clamp_min(float(eps))
    cosine = torch.clamp(
        (left * right).sum(dim=-1) / denominator, -1.0, 1.0
    )
    one_minus_cosine = (1.0 - cosine).clamp_min(0.0)
    radial = torch.sinh(0.5 * (left_norm - right_norm))
    angular = (
        0.5
        * torch.sinh(left_norm)
        * torch.sinh(right_norm)
        * one_minus_cosine
    )
    sinh_half_distance = torch.sqrt(
        radial.square() + angular + float(eps) * float(eps)
    )
    distance = 2.0 * torch.asinh(sinh_half_distance)
    if float(curvature) != 1.0:
        distance = distance / (float(curvature) ** 0.5)
    return distance


def geometry_distance_matrix(
    coords: np.ndarray,
    *,
    space: str,
    curvature: float = CURVATURE,
) -> np.ndarray:
    """Full symmetric pairwise distance matrix in the selected geometry."""
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 2:
        raise ValueError("coords must be 2-D")
    if space == "euclidean":
        return cdist(coords, coords, metric="euclidean")
    if space != "hyperbolic":
        raise ValueError("space must be euclidean or hyperbolic")
    tangent = torch.from_numpy(coords).to(torch.float64)
    distance = curvature_distance(
        tangent, tangent, curvature=float(curvature)
    ).numpy()
    distance = 0.5 * (distance + distance.T)
    np.fill_diagonal(distance, 0.0)
    return distance


def build_supervision_pools(
    labels: np.ndarray,
    *,
    pool_size: int = SUPERVISION_POOL_SIZE,
    seed: int = SEED,
) -> dict[int, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Build deterministic class-wise training pair pools from nested labels.

    ``labels`` has shape [n_levels, n_items], coarse to fine (levels 0..5).
    For level l in 1..n_levels-1:
      fine   = same fine label (level l)
      coarse = same coarse label (level l-1), different fine label
      inter  = different coarse label (level l-1)
    """
    labels = np.asarray(labels, dtype=np.int32)
    if labels.ndim != 2:
        raise ValueError("labels must be [n_levels, n_items]")
    n_items = labels.shape[1]
    if n_items < 2:
        raise ValueError("need at least two items")
    pair_i, pair_j = np.triu_indices(n_items, k=1)
    rng = np.random.default_rng(int(seed))
    pools: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for level in range(1, labels.shape[0]):
        coarse = labels[level - 1]
        fine = labels[level]
        ci, cj = coarse[pair_i], coarse[pair_j]
        fi, fj = fine[pair_i], fine[pair_j]
        masks = {
            "fine": fi == fj,
            "coarse": (ci == cj) & (fi != fj),
            "inter": ci != cj,
        }
        pools[level] = {}
        for name in RELATION_CLASSES:
            indices = np.flatnonzero(masks[name])
            if indices.size == 0:
                raise RuntimeError(
                    f"level {level} has no {name} relation pairs"
                )
            count = min(int(pool_size), int(indices.size))
            if count < indices.size:
                chosen = rng.choice(indices, size=count, replace=False)
            else:
                chosen = indices.copy()
            chosen = np.sort(chosen)
            pools[level][name] = (
                pair_i[chosen].astype(np.int64),
                pair_j[chosen].astype(np.int64),
            )
    return pools


def sample_relation_pairs(
    pools: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]],
    rng: np.random.Generator,
    *,
    per_class: int = RELATION_PAIR_SAMPLES,
) -> dict[int, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Sample a deterministic masked batch of pair endpoints from pools."""
    sampled: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for level in sorted(pools):
        sampled[level] = {}
        for name in RELATION_CLASSES:
            pair_i, pair_j = pools[level][name]
            count = min(int(per_class), int(pair_i.size))
            if count == 0:
                raise RuntimeError(f"empty supervision pool level={level} {name}")
            if count < pair_i.size:
                indices = rng.choice(pair_i.size, size=count, replace=False)
            else:
                indices = np.arange(pair_i.size)
            sampled[level][name] = (
                pair_i[indices].copy(),
                pair_j[indices].copy(),
            )
    return sampled


def scale_free_relation_order_loss(
    coords_ref: torch.Tensor,
    sampled_pairs: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]],
    *,
    space: str,
    curvature: float = CURVATURE,
) -> torch.Tensor:
    """Scale-free log-ratio ordering loss encouraging d_fine < d_coarse < d_inter."""
    if coords_ref.ndim != 2:
        raise ValueError("reference coordinates must be 2-D")
    level_losses = []
    for level in sorted(sampled_pairs):
        class_distances = {}
        for name in RELATION_CLASSES:
            left_index, right_index = sampled_pairs[level][name]
            left = torch.as_tensor(
                left_index, dtype=torch.long, device=coords_ref.device
            )
            right = torch.as_tensor(
                right_index, dtype=torch.long, device=coords_ref.device
            )
            class_distances[name] = paired_geometry_distance(
                coords_ref[left],
                coords_ref[right],
                space=space,
                curvature=curvature,
            )
        count = min(
            int(class_distances[name].numel()) for name in RELATION_CLASSES
        )
        if count == 0:
            raise RuntimeError(f"empty sampled relation batch level={level}")
        fine = class_distances["fine"][:count]
        coarse = class_distances["coarse"][:count]
        inter = class_distances["inter"][:count]
        eps = float(LOG_RATIO_EPS)
        level_losses.append(
            F.softplus(
                torch.log((fine + eps) / (coarse + eps))
            ).mean()
            + F.softplus(
                torch.log((coarse + eps) / (inter + eps))
            ).mean()
        )
    if not level_losses:
        raise ValueError("no sampled relation levels")
    return torch.stack(level_losses).mean()


def _split_path(split: str) -> Path:
    paths = {"train": TRAIN_PATH, "valid": VALID_PATH, "test": TEST_PATH}
    if split not in paths:
        raise ValueError(f"unknown split {split!r}")
    return paths[split]


def _transition_counts_from_split(split: str):
    import pandas as pd

    frame = pd.read_parquet(_split_path(split))
    last = (
        frame.groupby("user", sort=False).tail(1)
        if "user" in frame.columns
        else frame
    )
    counts = defaultdict(Counter)
    support = Counter()
    edge_count = 0
    for history, target in zip(last["history"], last["target"]):
        sequence = [int(x) for x in history] + [int(target)]
        for left, right in zip(sequence[:-1], sequence[1:]):
            if left == right:
                continue
            counts[left][right] += 1
            support[left] += 1
            edge_count += 1
    return counts, support, edge_count


def build_split_hierarchy(
    split: str,
    *,
    support_min: int = SUPPORT_MIN,
    thresholds: tuple[float, ...] = DISTANCE_THRESHOLDS,
) -> dict:
    """Build an exact-JSD average-linkage nested hierarchy from one split only."""
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform

    from tools.research.rq3_revision_p0_multigranularity import (
        cut_labels,
        dense_probability_rows,
        js_distance_matrix,
        verify_nested,
    )

    counts, support, edge_count = _transition_counts_from_split(split)
    items = sorted(
        int(item) for item, value in support.items() if value >= int(support_min)
    )
    if len(items) < 3:
        raise RuntimeError(f"{split} has too few reference items")
    probabilities = dense_probability_rows(counts, items)
    distance = js_distance_matrix(probabilities)
    tree = linkage(
        squareform(distance, checks=False).astype(np.float64),
        method="average",
    )
    labels = cut_labels(tree, thresholds)
    verify_nested(labels)
    path = _split_path(split)
    metadata = {
        "source_split": split,
        "source_path": str(path.relative_to(REPO)),
        "source_sha256": sha256(path),
        "support_min": int(support_min),
        "n_reference_items": int(len(items)),
        "n_transition_edges": int(edge_count),
        "jsd_thresholds": [float(x) for x in thresholds],
        "similarity_thresholds": [float(1.0 - x) for x in thresholds],
        "n_clusters_by_level": [
            int(np.unique(labels[level]).size)
            for level in range(labels.shape[0])
        ],
        "nested": True,
    }
    if split == "train" and P0_CLUSTER_PATH.is_file():
        with np.load(P0_CLUSTER_PATH, allow_pickle=False) as p0:
            metadata["matches_p0_clusters"] = bool(
                np.array_equal(np.asarray(p0["item_ids"], dtype=np.int64), items)
                and np.array_equal(
                    np.asarray(p0["labels"], dtype=np.int32), labels
                )
                and np.allclose(
                    np.asarray(p0["thresholds"], dtype=np.float64),
                    np.asarray(thresholds, dtype=np.float64),
                )
            )
    return {
        "item_ids": np.asarray(items, dtype=np.int64),
        "labels": labels.astype(np.int32),
        "thresholds": np.asarray(thresholds, dtype=np.float64),
        "similarities": np.asarray(
            [1.0 - float(x) for x in thresholds], dtype=np.float64
        ),
        "metadata": metadata,
    }


def save_hierarchy(path: Path, hierarchy: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        item_ids=np.asarray(hierarchy["item_ids"], dtype=np.int64),
        labels=np.asarray(hierarchy["labels"], dtype=np.int32),
        thresholds=np.asarray(hierarchy["thresholds"], dtype=np.float64),
        similarities=np.asarray(hierarchy["similarities"], dtype=np.float64),
    )


def load_hierarchy(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {
            "item_ids": np.asarray(data["item_ids"], dtype=np.int64),
            "labels": np.asarray(data["labels"], dtype=np.int32),
            "thresholds": np.asarray(data["thresholds"], dtype=np.float64),
            "similarities": np.asarray(data["similarities"], dtype=np.float64),
        }


def save_supervision_pools(
    path: Path,
    item_ids: np.ndarray,
    labels: np.ndarray,
    thresholds: np.ndarray,
    pools: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]],
) -> None:
    arrays = {
        "item_ids": np.asarray(item_ids, dtype=np.int64),
        "labels": np.asarray(labels, dtype=np.int32),
        "thresholds": np.asarray(thresholds, dtype=np.float64),
    }
    for level in sorted(pools):
        for name in RELATION_CLASSES:
            pair_i, pair_j = pools[level][name]
            arrays[f"level_{level}_{name}_i"] = np.asarray(pair_i, dtype=np.int32)
            arrays[f"level_{level}_{name}_j"] = np.asarray(pair_j, dtype=np.int32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_supervision_pools(path: Path):
    with np.load(path, allow_pickle=False) as data:
        item_ids = np.asarray(data["item_ids"], dtype=np.int64)
        labels = np.asarray(data["labels"], dtype=np.int32)
        thresholds = np.asarray(data["thresholds"], dtype=np.float64)
        pools: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        for level in range(1, labels.shape[0]):
            pools[level] = {}
            for name in RELATION_CLASSES:
                pools[level][name] = (
                    np.asarray(data[f"level_{level}_{name}_i"], dtype=np.int64),
                    np.asarray(data[f"level_{level}_{name}_j"], dtype=np.int64),
                )
    return item_ids, labels, thresholds, pools


def prepare_relation_data() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    hierarchies = {}
    for split in ("train", "valid", "test"):
        path = OUT_DIR / f"relation_{split}_hierarchy.npz"
        hierarchy = build_split_hierarchy(split)
        save_hierarchy(path, hierarchy)
        hierarchies[split] = {
            "path": str(path.relative_to(REPO)),
            "sha256": sha256(path),
            **hierarchy["metadata"],
        }
        print(
            f"[rq2mg:prepare] {split} ref={len(hierarchy['item_ids'])} "
            f"clusters={hierarchy['metadata']['n_clusters_by_level']}",
            flush=True,
        )
    train_hierarchy = load_hierarchy(OUT_DIR / "relation_train_hierarchy.npz")
    pools = build_supervision_pools(
        train_hierarchy["labels"],
        pool_size=SUPERVISION_POOL_SIZE,
        seed=SEED,
    )
    supervision_path = OUT_DIR / "relation_supervision_pools.npz"
    save_supervision_pools(
        supervision_path,
        train_hierarchy["item_ids"],
        train_hierarchy["labels"],
        train_hierarchy["thresholds"],
        pools,
    )
    supervision_meta = {
        "schema": "genrec.rq2.multigranularity_geometry.supervision/1",
        "source_split": "train",
        "source_path": str(TRAIN_PATH.relative_to(REPO)),
        "source_sha256": sha256(TRAIN_PATH),
        "uses_only_training_interactions": True,
        "support_min": SUPPORT_MIN,
        "thresholds": list(DISTANCE_THRESHOLDS),
        "pool_size": SUPERVISION_POOL_SIZE,
        "seed": SEED,
        "levels": [
            {
                "level": int(level),
                "pool_counts": {
                    name: int(pools[level][name][0].size)
                    for name in RELATION_CLASSES
                },
            }
            for level in sorted(pools)
        ],
    }
    supervision_meta_path = OUT_DIR / "relation_supervision_pools_metadata.json"
    supervision_meta_path.write_text(
        json.dumps(supervision_meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema": "genrec.rq2.multigranularity_geometry.manifest/1",
        "dataset": "Amazon_2018_Instruments",
        "groups": GROUP_SPECS,
        "config": {
            "dim": DIM,
            "curvature": CURVATURE,
            "fuse_normalize": True,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "candidate_weight_decay": CANDIDATE_WEIGHT_DECAY,
            "seed": SEED,
            "relation_loss_weight": RELATION_LOSS_WEIGHT,
            "relation_pair_samples_per_class_per_level": RELATION_PAIR_SAMPLES,
            "relation_supervision_pool_size": SUPERVISION_POOL_SIZE,
            "relation_rng_seed": RELATION_RNG_SEED,
            "support_min": SUPPORT_MIN,
            "distance_thresholds": list(DISTANCE_THRESHOLDS),
        },
        "inputs": {
            "train_parquet_sha256": sha256(TRAIN_PATH),
            "valid_parquet_sha256": sha256(VALID_PATH),
            "test_parquet_sha256": sha256(TEST_PATH),
            "views_cache_path": str(CACHE_PATH.relative_to(REPO)),
            "views_cache_sha256": sha256(CACHE_PATH),
        },
        "hierarchies": hierarchies,
        "supervision_pools": {
            "path": str(supervision_path.relative_to(REPO)),
            "sha256": sha256(supervision_path),
            "metadata_path": str(supervision_meta_path.relative_to(REPO)),
            "metadata_sha256": sha256(supervision_meta_path),
            **supervision_meta,
        },
        "elapsed_s": float(time.time() - t0),
    }
    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[rq2mg:prepare] wrote {manifest_path}", flush=True)
    return manifest


def load_views_from_cache():
    from tools.research.rq3_revision_run_group import load_views

    return load_views()


def load_split_events(path: Path) -> tuple[np.ndarray, np.ndarray]:
    import pandas as pd

    frame = pd.read_parquet(path)
    last = (
        frame.groupby("user", sort=False).tail(1)
        if "user" in frame.columns
        else frame
    )
    anchors = []
    targets = []
    for history, target in zip(last["history"], last["target"]):
        sequence = [int(x) for x in history]
        if not sequence:
            continue
        anchors.append(sequence[-1])
        targets.append(int(target))
    return (
        np.asarray(anchors, dtype=np.int64),
        np.asarray(targets, dtype=np.int64),
    )


def train_events_and_catalog():
    from tools.research.rq3_revision_run_group import train_and_valid_events

    train_anchor, train_target, valid_anchor, valid_target, catalog_ids = (
        train_and_valid_events()
    )
    test_anchor, test_target = load_split_events(TEST_PATH)
    return {
        "train_anchors": np.asarray(train_anchor, dtype=np.int64),
        "train_targets": np.asarray(train_target, dtype=np.int64),
        "valid_anchors": np.asarray(valid_anchor, dtype=np.int64),
        "valid_targets": np.asarray(valid_target, dtype=np.int64),
        "test_anchors": np.asarray(test_anchor, dtype=np.int64),
        "test_targets": np.asarray(test_target, dtype=np.int64),
        "catalog_ids": np.asarray(catalog_ids, dtype=np.int64),
    }


def ranking_logits(
    query: torch.Tensor,
    candidate_weight: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    catalog_t: torch.Tensor,
    *,
    space: str,
    curvature: float,
    temperature: float,
    mask_self: bool,
) -> torch.Tensor:
    if space == "euclidean":
        raw = query @ candidate_weight.t()
    elif space == "hyperbolic":
        raw = -curvature_distance(
            query, candidate_weight, curvature=float(curvature)
        )
    else:
        raise ValueError(space)
    logits = raw * float(temperature)
    if mask_self:
        self_mask = (
            catalog_t.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
        )
        logits = logits.masked_fill(self_mask, NO_SELF_LOGIT)
    return logits


def initial_ranking_logit_std(
    *,
    space: str,
    views_t,
    valid_t,
    anchor_t,
    catalog_t,
    device: torch.device,
    seed: int = SEED,
    fuse_normalize: bool = True,
    max_norm: float = RADIAL_MAX_NORM,
) -> float:
    from tools.research.rq3_revision_run_group import set_seed

    set_seed(int(seed))
    fusion = ControlledViewFusion(
        num_views=len(M.MOTIF_NAMES),
        view_dim=M.VIEW_DIM,
        fusion_dim=DIM,
        fuse_normalize=bool(fuse_normalize),
        max_norm=float(max_norm),
    ).to(device)
    candidates = nn.Embedding(len(catalog_t), DIM).to(device)
    nn.init.xavier_normal_(candidates.weight)
    fusion.eval()
    candidates.eval()
    with torch.no_grad():
        fused_all, _ = fusion(views_t, valid_t)
        batch_anchor = anchor_t[:CALIBRATION_ANCHORS]
        raw = ranking_logits(
            fused_all[batch_anchor],
            candidates.weight,
            batch_anchor,
            catalog_t,
            space=space,
            curvature=CURVATURE,
            temperature=1.0,
            mask_self=False,
        )
        self_mask = (
            catalog_t.unsqueeze(0) == batch_anchor.unsqueeze(1)
        )
        scores = raw[~self_mask]
        return float(scores.std(unbiased=False).item())


def ranking_metrics_from_arrays(
    coords: np.ndarray,
    candidate_weight: np.ndarray,
    valid: np.ndarray,
    anchors: np.ndarray,
    targets: np.ndarray,
    catalog_ids: np.ndarray,
    *,
    space: str,
    temperature: float,
    curvature: float,
    device: torch.device,
    chunk_size: int = 2048,
) -> dict:
    valid = np.asarray(valid, dtype=bool)
    catalog_index = {
        int(item): index for index, item in enumerate(catalog_ids)
    }
    keep = np.asarray(
        [
            bool(valid[int(anchor)]) and int(target) in catalog_index
            for anchor, target in zip(anchors, targets)
        ],
        dtype=bool,
    )
    anchor_ids = np.asarray(anchors, dtype=np.int64)[keep]
    target_ids = np.asarray(targets, dtype=np.int64)[keep]
    if anchor_ids.size == 0:
        return {
            "events": 0,
            "loss": None,
            "top1": None,
            "top5": None,
            "top10": None,
        }
    target_rows = np.asarray(
        [catalog_index[int(t)] for t in target_ids], dtype=np.int64
    )
    coords_t = torch.as_tensor(coords, dtype=torch.float32, device=device)
    candidate_t = torch.as_tensor(
        candidate_weight, dtype=torch.float32, device=device
    )
    catalog_t = torch.as_tensor(catalog_ids, dtype=torch.long, device=device)
    losses_sum = 0.0
    hits = {1: 0, 5: 0, 10: 0}
    mask_self = space == "hyperbolic"
    for start in range(0, anchor_ids.size, int(chunk_size)):
        chunk = slice(start, min(start + int(chunk_size), anchor_ids.size))
        a_t = torch.as_tensor(
            anchor_ids[chunk], dtype=torch.long, device=device
        )
        t_t = torch.as_tensor(
            target_rows[chunk], dtype=torch.long, device=device
        )
        logits = ranking_logits(
            coords_t[a_t],
            candidate_t,
            a_t,
            catalog_t,
            space=space,
            curvature=curvature,
            temperature=temperature,
            mask_self=mask_self,
        )
        losses_sum += float(
            F.cross_entropy(logits, t_t, reduction="sum").item()
        )
        for k in hits:
            top = torch.topk(logits, k=k, dim=1).indices
            hits[k] += int(
                (top == t_t.unsqueeze(1)).any(dim=1).sum().item()
            )
    n = int(anchor_ids.size)
    return {
        "events": n,
        "loss": losses_sum / float(n),
        "top1": hits[1] / float(n),
        "top5": hits[5] / float(n),
        "top10": hits[10] / float(n),
    }


def run_group(
    group: str,
    *,
    device: torch.device,
    log_every: int = 10,
) -> dict:
    from tools.research.rq3_revision_run_group import set_seed

    if group not in GROUP_SPECS:
        raise ValueError(f"unknown group {group!r}")
    spec = GROUP_SPECS[group]
    space = spec["space"]
    relation_supervision = bool(spec["relation_supervision"])
    fuse_normalize = bool(spec["fuse_normalize"])
    tag = group
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    views, valids = load_views_from_cache()
    events = train_events_and_catalog()
    catalog_ids = events["catalog_ids"]
    catalog_index = {
        int(item): index for index, item in enumerate(catalog_ids)
    }
    torch.use_deterministic_algorithms(True, warn_only=True)
    set_seed(SEED)
    views_t = [
        torch.as_tensor(views[name], dtype=torch.float32, device=device)
        for name in M.MOTIF_NAMES
    ]
    valid_t = [
        torch.as_tensor(valids[name], dtype=torch.bool, device=device)
        for name in M.MOTIF_NAMES
    ]
    catalog_t = torch.as_tensor(catalog_ids, dtype=torch.long, device=device)
    with torch.no_grad():
        probe = ControlledViewFusion(
            num_views=len(M.MOTIF_NAMES),
            view_dim=M.VIEW_DIM,
            fusion_dim=DIM,
            fuse_normalize=fuse_normalize,
            max_norm=RADIAL_MAX_NORM,
        ).to(device)
        _, probe_valid = probe(views_t, valid_t)
        valid_probe = probe_valid.detach().cpu().numpy()
    keep = np.asarray(
        [
            bool(valid_probe[int(anchor)])
            and int(target) in catalog_index
            for anchor, target in zip(
                events["train_anchors"], events["train_targets"]
            )
        ],
        dtype=bool,
    )
    anchor_ids = events["train_anchors"][keep]
    target_ids = events["train_targets"][keep]
    target_index = np.asarray(
        [catalog_index[int(t)] for t in target_ids], dtype=np.int64
    )
    anchor_t = torch.as_tensor(
        anchor_ids, dtype=torch.long, device=device
    )
    target_t = torch.as_tensor(
        target_index, dtype=torch.long, device=device
    )

    reference_std = initial_ranking_logit_std(
        space="euclidean",
        views_t=views_t,
        valid_t=valid_t,
        anchor_t=anchor_t,
        catalog_t=catalog_t,
        device=device,
        seed=SEED,
        fuse_normalize=fuse_normalize,
        max_norm=RADIAL_MAX_NORM,
    )
    if space == "euclidean":
        unscaled_std = reference_std
        temperature = 1.0
    else:
        unscaled_std = initial_ranking_logit_std(
            space="hyperbolic",
            views_t=views_t,
            valid_t=valid_t,
            anchor_t=anchor_t,
            catalog_t=catalog_t,
            device=device,
            seed=SEED,
            fuse_normalize=fuse_normalize,
            max_norm=RADIAL_MAX_NORM,
        )
        if unscaled_std <= 0.0 or not np.isfinite(unscaled_std):
            raise RuntimeError("non-finite hyperbolic initial logit std")
        temperature = float(reference_std / unscaled_std)

    ref_item_ids = None
    supervision_pools = None
    supervision_meta = None
    if relation_supervision:
        meta_path = RELATION_DATA_DIR / "relation_supervision_pools_metadata.json"
        pools_path = RELATION_DATA_DIR / "relation_supervision_pools.npz"
        if not meta_path.is_file() or not pools_path.is_file():
            raise FileNotFoundError(
                "run prepare before training relation-supervised groups"
            )
        supervision_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if supervision_meta.get("source_split") != "train":
            raise RuntimeError(
                "relation supervision must come from train interactions only"
            )
        ref_item_ids, _, _, supervision_pools = load_supervision_pools(
            pools_path
        )

    set_seed(SEED)
    fusion = ControlledViewFusion(
        num_views=len(M.MOTIF_NAMES),
        view_dim=M.VIEW_DIM,
        fusion_dim=DIM,
        fuse_normalize=fuse_normalize,
        max_norm=RADIAL_MAX_NORM,
    ).to(device)
    candidates = nn.Embedding(len(catalog_ids), DIM).to(device)
    nn.init.xavier_normal_(candidates.weight)
    num_items = int(views_t[0].shape[0])
    radial_param = nn.Parameter(
        torch.full(
            (num_items, 1),
            RADIAL_INIT_PARAM,
            dtype=torch.float32,
            device=device,
        )
    )
    optimizer = torch.optim.AdamW(
        [
            {
                "params": list(fusion.parameters()),
                "weight_decay": WEIGHT_DECAY,
            },
            {
                "params": [radial_param],
                "weight_decay": 0.0,
            },
            {
                "params": list(candidates.parameters()),
                "weight_decay": CANDIDATE_WEIGHT_DECAY,
            },
        ],
        lr=LR,
    )
    parameters = (
        list(fusion.parameters())
        + [radial_param]
        + list(candidates.parameters())
    )
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    relation_rng = np.random.default_rng(RELATION_RNG_SEED)
    ref_item_ids_t = (
        torch.as_tensor(ref_item_ids, dtype=torch.long, device=device)
        if ref_item_ids is not None
        else None
    )
    event_count = len(anchor_ids)
    valid_item_mask_t = torch.stack(valid_t, dim=1).any(dim=1)
    first_total = first_rank = first_relation = first_iso = first_anchor = None
    last_total = last_rank = last_relation = last_iso = last_anchor = None
    t0 = time.time()
    for epoch in range(1, int(EPOCHS) + 1):
        fusion.train()
        candidates.train()
        permutation = torch.randperm(event_count, generator=generator)
        total_losses = []
        rank_losses = []
        relation_losses = []
        iso_losses = []
        anchor_losses = []
        for start in range(0, event_count, BATCH_SIZE):
            batch_indices = permutation[start:start + BATCH_SIZE].to(device)
            batch_anchor = anchor_t[batch_indices]
            batch_target = target_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            fused_all, _ = fusion(views_t, valid_t)
            coords_all = decoupled_tangent_coordinates(
                fused_all,
                radial_param,
                valid_item_mask_t,
                max_norm=RADIAL_MAX_NORM,
            )
            logits = ranking_logits(
                coords_all[batch_anchor],
                candidates.weight,
                batch_anchor,
                catalog_t,
                space=space,
                curvature=CURVATURE,
                temperature=temperature,
                mask_self=(space == "hyperbolic"),
            )
            rank_loss = F.cross_entropy(logits, batch_target)
            iso_loss = isotropic_second_moment_loss(
                fused_all[valid_item_mask_t]
            )
            anchor_loss = radial_anchor_loss(
                radial_param,
                valid_item_mask_t,
                max_norm=RADIAL_MAX_NORM,
            )
            loss = rank_loss
            if ISOTROPY_WEIGHT > 0.0:
                loss = loss + ISOTROPY_WEIGHT * iso_loss
            if RADIAL_ANCHOR_WEIGHT > 0.0:
                loss = loss + RADIAL_ANCHOR_WEIGHT * anchor_loss
            if relation_supervision:
                sampled = sample_relation_pairs(
                    supervision_pools,
                    relation_rng,
                    per_class=RELATION_PAIR_SAMPLES,
                )
                relation_loss = scale_free_relation_order_loss(
                    coords_all[ref_item_ids_t],
                    sampled,
                    space=space,
                    curvature=CURVATURE,
                )
                loss = loss + RELATION_LOSS_WEIGHT * relation_loss
                relation_losses.append(
                    float(relation_loss.detach().cpu().item())
                )
            iso_losses.append(float(iso_loss.detach().cpu().item()))
            anchor_losses.append(
                float(anchor_loss.detach().cpu().item())
            )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(
                    f"non-finite loss epoch={epoch} group={group}"
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            total_losses.append(float(loss.detach().cpu().item()))
            rank_losses.append(float(rank_loss.detach().cpu().item()))
        mean_total = float(np.mean(total_losses)) if total_losses else 0.0
        mean_rank = float(np.mean(rank_losses)) if rank_losses else 0.0
        mean_relation = (
            float(np.mean(relation_losses)) if relation_losses else None
        )
        mean_iso = float(np.mean(iso_losses)) if iso_losses else None
        mean_anchor = (
            float(np.mean(anchor_losses)) if anchor_losses else None
        )
        if first_total is None:
            first_total = mean_total
            first_rank = mean_rank
            first_relation = mean_relation
            first_iso = mean_iso
            first_anchor = mean_anchor
        last_total = mean_total
        last_rank = mean_rank
        last_relation = mean_relation
        last_iso = mean_iso
        last_anchor = mean_anchor
        if log_every and (
            epoch == 1 or epoch % int(log_every) == 0 or epoch == EPOCHS
        ):
            relation_text = (
                f" relation={mean_relation:.6f}"
                if mean_relation is not None
                else ""
            )
            iso_text = f" iso={mean_iso:.6f}" if mean_iso is not None else ""
            anchor_text = (
                f" anchor={mean_anchor:.6f}"
                if mean_anchor is not None
                else ""
            )
            print(
                f"[rq2mg:{tag}] epoch={epoch} loss={mean_total:.6f} "
                f"rank={mean_rank:.6f}{relation_text}{iso_text}{anchor_text}",
                flush=True,
            )

    fusion.eval()
    candidates.eval()
    with torch.no_grad():
        fused_all, item_valid = fusion(views_t, valid_t)
        coords_t = decoupled_tangent_coordinates(
            fused_all,
            radial_param,
            item_valid,
            max_norm=RADIAL_MAX_NORM,
        )
        coords = coords_t.detach().cpu().numpy().astype(np.float32)
        valid = item_valid.detach().cpu().numpy().astype(bool)
        coords[~valid] = 0.0
        candidate_weight = (
            candidates.weight.detach().cpu().numpy().astype(np.float32)
        )
    training_metrics = ranking_metrics_from_arrays(
        coords,
        candidate_weight,
        valid,
        events["train_anchors"],
        events["train_targets"],
        catalog_ids,
        space=space,
        temperature=temperature,
        curvature=CURVATURE,
        device=device,
    )
    valid_metrics = ranking_metrics_from_arrays(
        coords,
        candidate_weight,
        valid,
        events["valid_anchors"],
        events["valid_targets"],
        catalog_ids,
        space=space,
        temperature=temperature,
        curvature=CURVATURE,
        device=device,
    )
    test_metrics = ranking_metrics_from_arrays(
        coords,
        candidate_weight,
        valid,
        events["test_anchors"],
        events["test_targets"],
        catalog_ids,
        space=space,
        temperature=temperature,
        curvature=CURVATURE,
        device=device,
    )

    valid_coords = coords[valid]
    norms = np.linalg.norm(valid_coords, axis=1)
    covariance = np.cov(valid_coords, rowvar=False, bias=True)
    eigenvalues = np.maximum(np.linalg.eigvalsh(covariance)[::-1], 0.0)
    effective_rank = float(
        (eigenvalues.sum() ** 2)
        / max(float((eigenvalues ** 2).sum()), EFFECTIVE_RANK_EPS)
    )
    eigenvalue_sum = max(float(eigenvalues.sum()), EFFECTIVE_RANK_EPS)
    coordinates_stats = {
        "norm_mean": float(norms.mean()),
        "norm_std": float(norms.std()),
        "norm_min": float(norms.min()),
        "norm_max": float(norms.max()),
        "mean_pairwise_cos": float(
            np.linalg.norm(valid_coords.mean(axis=0)) ** 2
            / max(float(np.mean(norms ** 2)), EFFECTIVE_RANK_EPS)
        ),
        "effective_rank": effective_rank,
        "top1_variance_fraction": float(eigenvalues[0] / eigenvalue_sum),
        "dimension_variance": [
            float(x) for x in (eigenvalues / eigenvalue_sum).tolist()
        ],
    }

    n_items = coords.shape[0]
    header = {
        "graph_sha256": M.GRAPH_SHA256,
        "train_sha256": M.TRAIN_SHA256,
        "items_sha256": M.ITEMS_SHA256,
        "embedding_sha256": M.EMBEDDING_SHA256,
        "seed": int(SEED),
        "coord_dim": int(DIM),
        "second_order": float(M.SECOND_ORDER),
        "fusion_epochs": int(EPOCHS),
        "fusion_batch_size": int(BATCH_SIZE),
        "event_count": int(event_count),
        "catalog_size": int(len(catalog_ids)),
    }
    digest = M.compute_target_digest(
        coords,
        valid.astype(np.uint8),
        np.arange(n_items, dtype=np.int64),
        header,
    )
    target_path = TARGET_DIR / f"rq3r148_{tag}_target.npz"
    np.savez(
        target_path,
        coords=coords.astype(np.float32),
        valid=valid.astype(np.uint8),
        item_ids=np.arange(n_items, dtype=np.int64),
        content_digest=np.array(digest),
        candidate_weight=candidate_weight.astype(np.float32),
        graph_sha256=np.array(M.GRAPH_SHA256),
        train_sha256=np.array(M.TRAIN_SHA256),
        items_sha256=np.array(M.ITEMS_SHA256),
        embedding_sha256=np.array(M.EMBEDDING_SHA256),
        seed=np.array(int(SEED), dtype=np.int64),
        coord_dim=np.array(int(DIM), dtype=np.int64),
        second_order=np.array(M.SECOND_ORDER, dtype=np.float64),
        fusion_epochs=np.array(int(EPOCHS), dtype=np.int64),
        fusion_batch_size=np.array(int(BATCH_SIZE), dtype=np.int64),
        event_count=np.array(int(event_count), dtype=np.int64),
        catalog_size=np.array(int(len(catalog_ids)), dtype=np.int64),
        curvature=np.array(float(CURVATURE), dtype=np.float64),
        temperature=np.array(float(temperature), dtype=np.float64),
        geometry=np.array(space),
        relation_supervision=np.array(bool(relation_supervision)),
    )
    stats = {
        "schema": "genrec.rq2.multigranularity_geometry.target_stats/1",
        "group": group,
        "label": spec["label"],
        "space": space,
        "relation_supervision": bool(relation_supervision),
        "fuse_normalize": bool(fuse_normalize),
        "radial_max_norm": float(RADIAL_MAX_NORM),
        "radial_init_radius": float(RADIAL_INIT_RADIUS),
        "radial_init_param": float(RADIAL_INIT_PARAM),
        "radial_anchor_weight": float(RADIAL_ANCHOR_WEIGHT),
        "dim": int(DIM),
        "curvature": float(CURVATURE),
        "temperature": float(temperature),
        "temperature_reference_std": float(reference_std),
        "unscaled_initial_logit_std": float(unscaled_std),
        "target_path": str(target_path.relative_to(REPO)),
        "target_sha256": sha256(target_path),
        "content_digest": digest,
        "header": header,
        "relation_supervision_config": {
            "enabled": bool(relation_supervision),
            "source_split": (
                supervision_meta["source_split"]
                if supervision_meta is not None
                else None
            ),
            "source_path": (
                supervision_meta["source_path"]
                if supervision_meta is not None
                else None
            ),
            "source_sha256": (
                supervision_meta["source_sha256"]
                if supervision_meta is not None
                else None
            ),
            "loss_weight": float(RELATION_LOSS_WEIGHT),
            "pair_samples_per_class_per_level": int(
                RELATION_PAIR_SAMPLES
            ),
            "rng_seed": int(RELATION_RNG_SEED),
            "loss_definition": (
                "scale-free mean over levels 1..5 of "
                "softplus(log((d_fine+eps)/(d_coarse+eps))) + "
                "softplus(log((d_coarse+eps)/(d_inter+eps))) with "
                "eps=1e-6 on independently sampled class pairs; all labels "
                "from training interactions only"
            ),
        },
        "training": {
            "events": int(event_count),
            "dropped_events": int(len(events["train_anchors"]) - event_count),
            "catalog": int(len(catalog_ids)),
            "epochs": int(EPOCHS),
            "batch_size": int(BATCH_SIZE),
            "lr": float(LR),
            "weight_decay": float(WEIGHT_DECAY),
            "candidate_weight_decay": float(CANDIDATE_WEIGHT_DECAY),
            "initial_total_loss": float(first_total),
            "final_total_loss": float(last_total),
            "initial_ranking_loss": float(first_rank),
            "final_ranking_loss": float(last_rank),
            "initial_relation_loss": (
                float(first_relation)
                if first_relation is not None
                else None
            ),
            "final_relation_loss": (
                float(last_relation)
                if last_relation is not None
                else None
            ),
            "isotropic_loss_weight": float(ISOTROPY_WEIGHT),
            "initial_isotropic_loss": (
                float(first_iso) if first_iso is not None else None
            ),
            "final_isotropic_loss": (
                float(last_iso) if last_iso is not None else None
            ),
            "radial_anchor_weight": float(RADIAL_ANCHOR_WEIGHT),
            "initial_radial_anchor_loss": (
                float(first_anchor) if first_anchor is not None else None
            ),
            "final_radial_anchor_loss": (
                float(last_anchor) if last_anchor is not None else None
            ),
            "wall_time_s": float(time.time() - t0),
        },
        "ranking": {
            "train": training_metrics,
            "valid": valid_metrics,
            "test": test_metrics,
        },
        "coordinates": coordinates_stats,
        "coverage": float(valid.mean()),
        "protocol": {
            "three_motif_views": list(M.MOTIF_NAMES),
            "shared_architecture": (
                "v3 ViewFusion masked attention produces unit-norm 32-d "
                "angular directions u_i with restored angular isotropic "
                "second-moment regularization on U; a decoupled per-item "
                "bounded radial scalar r_i=4*sigmoid(s_i) initialized at "
                "r_i=1 forms z_i=r_i*u_i, with radial anchor penalty toward "
                "r_i=1 on valid items; shared by all four groups; geometry "
                "only changes distance/ranking logits for A-D"
            ),
            "ranking_logits": (
                "Euclidean dot-product candidate logits; Hyperbolic negative "
                "curvature-1 Lorentz distance candidate logits with temperature "
                "calibrated to initial Euclidean non-self logit std"
            ),
            "isotropy_regularization": (
                "Enabled on unit angular directions U with fixed weight 1.0: "
                "D*||U^T U/N - I/D||_F^2; prevents angular collapse while "
                "per-item bounded radial scalar r_i=4*sigmoid(s_i) remains "
                "decoupled and free"
            ),
            "radial_control": (
                "decoupled direction-radius: u_i from v3 unit-normalized "
                "ViewFusion; r_i=4*sigmoid(s_i) initialized at r_i=1 "
                "(s_i=log(1/3)); z_i=r_i*u_i; invalid rows zeroed"
            ),
            "radial_anchor_regularization": (
                "fixed weight 1.0 mean over valid items of (log r_i)^2, "
                "anchoring radial scalars to unit radius r_i=1 while "
                "allowing train-only relation supervision to drive "
                "relation-aware radial structure; invalid rows excluded"
            ),
            "evaluation_supervision_data": (
                "relation supervision pools built from train.parquet only; "
                "independent valid.parquet and test.parquet hierarchies are "
                "used only for evaluation"
            ),
        },
    }
    stats_path = TARGET_DIR / f"rq3r148_{tag}_stats.json"
    stats_path.write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "group": group,
                "space": space,
                "relation_supervision": bool(relation_supervision),
                "temperature": float(temperature),
                "train_top10": training_metrics.get("top10"),
                "valid_top10": valid_metrics.get("top10"),
                "test_top10": test_metrics.get("top10"),
                "initial_total_loss": float(first_total),
                "final_total_loss": float(last_total),
                "initial_relation_loss": (
                    float(first_relation)
                    if first_relation is not None
                    else None
                ),
                "final_relation_loss": (
                    float(last_relation)
                    if last_relation is not None
                    else None
                ),
                "initial_radial_anchor_loss": (
                    float(first_anchor)
                    if first_anchor is not None
                    else None
                ),
                "final_radial_anchor_loss": (
                    float(last_anchor)
                    if last_anchor is not None
                    else None
                ),
                "effective_rank": effective_rank,
                "target_sha256": stats["target_sha256"],
                "wall_time_s": stats["training"]["wall_time_s"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )
    return stats


def evaluate_group_relation(
    *,
    coords: np.ndarray,
    valid: np.ndarray,
    hierarchy: dict,
    space: str,
    curvature: float,
) -> dict:
    from tools.research.rq3_revision_p2_geometry import relation_levels

    items = np.asarray(hierarchy["item_ids"], dtype=np.int64)
    if not np.asarray(valid, dtype=bool)[items].all():
        raise RuntimeError("reference item lacks valid fused coordinates")
    distance = geometry_distance_matrix(
        np.asarray(coords, dtype=np.float64)[items],
        space=space,
        curvature=float(curvature),
    )
    pair_i, pair_j = np.triu_indices(items.size, k=1)
    return relation_levels(
        distance,
        pair_i,
        pair_j,
        np.asarray(hierarchy["labels"], dtype=np.int32),
        np.asarray(hierarchy["thresholds"], dtype=np.float64),
    )


def overall_metrics_from_levels(relations: dict) -> dict:
    levels = relations["levels"]
    def mean_of(key_path: str, root_key: str | None = None):
        values = []
        for level in levels:
            source = level if root_key is None else level[root_key]
            value = source.get(key_path)
            if value is not None:
                values.append(float(value))
        return float(np.mean(values)) if values else None

    return {
        "level5": levels[-1],
        "mean_across_levels": {
            "fine_norm": mean_of("fine_same", "distance_means_normalized"),
            "coarse_norm": mean_of(
                "coarse_same_cross_fine", "distance_means_normalized"
            ),
            "inter_norm": mean_of("inter_coarse", "distance_means_normalized"),
            "prob_joint_order": mean_of(
                "joint_triple_order", "order_probabilities"
            ),
            "coarse_neighbor_purity": mean_of(
                "coarse_neighbor_purity_at_10"
            ),
            "fine_neighbor_purity": mean_of(
                "fine_neighbor_purity_at_10"
            ),
        },
    }


def evaluate_all_groups() -> dict:
    manifest_path = OUT_DIR / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("run prepare before evaluate")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    hierarchies = {}
    for split in ("train", "valid", "test"):
        path = OUT_DIR / f"relation_{split}_hierarchy.npz"
        if not path.is_file():
            raise FileNotFoundError(f"missing hierarchy {path}")
        hierarchies[split] = {
            "name": split,
            "independent_of_training": split != "train",
            **load_hierarchy(path),
        }
    events = train_events_and_catalog()
    catalog_ids = events["catalog_ids"]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    groups = {}
    for group in GROUP_SPECS:
        stats_path = TARGET_DIR / f"rq3r148_{group}_stats.json"
        if not stats_path.is_file():
            raise FileNotFoundError(f"missing target stats {stats_path}")
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        target_path = REPO / stats["target_path"]
        with np.load(target_path, allow_pickle=False) as data:
            coords = np.asarray(data["coords"], dtype=np.float32)
            valid = np.asarray(data["valid"], dtype=np.uint8).astype(bool)
            candidate_weight = np.asarray(
                data["candidate_weight"], dtype=np.float32
            )
        space = stats["space"]
        curvature = float(stats["curvature"])
        temperature = float(stats["temperature"])
        ranking = {
            "train": ranking_metrics_from_arrays(
                coords,
                candidate_weight,
                valid,
                events["train_anchors"],
                events["train_targets"],
                catalog_ids,
                space=space,
                temperature=temperature,
                curvature=curvature,
                device=device,
            ),
            "valid": ranking_metrics_from_arrays(
                coords,
                candidate_weight,
                valid,
                events["valid_anchors"],
                events["valid_targets"],
                catalog_ids,
                space=space,
                temperature=temperature,
                curvature=curvature,
                device=device,
            ),
            "test": ranking_metrics_from_arrays(
                coords,
                candidate_weight,
                valid,
                events["test_anchors"],
                events["test_targets"],
                catalog_ids,
                space=space,
                temperature=temperature,
                curvature=curvature,
                device=device,
            ),
        }
        relation_splits = {}
        for split in ("train", "valid", "test"):
            result = evaluate_group_relation(
                coords=coords,
                valid=valid,
                hierarchy=hierarchies[split],
                space=space,
                curvature=curvature,
            )
            relation_splits[split] = {
                **result,
                "summary": overall_metrics_from_levels(result),
            }
        groups[group] = {
            "group": group,
            "label": stats["label"],
            "space": space,
            "relation_supervision": bool(stats["relation_supervision"]),
            "temperature": temperature,
            "target_path": stats["target_path"],
            "target_sha256": stats["target_sha256"],
            "content_digest": stats["content_digest"],
            "coordinates": stats["coordinates"],
            "training": stats["training"],
            "ranking": ranking,
            "ranking_matches_training_artifacts": {
                split: bool(
                    ranking[split].get("events")
                    == stats["ranking"][split].get("events")
                    and all(
                        (
                            ranking[split].get(key) is None
                            and stats["ranking"][split].get(key) is None
                        )
                        or np.isclose(
                            float(ranking[split].get(key)),
                            float(stats["ranking"][split].get(key)),
                            atol=1e-9,
                            rtol=0.0,
                        )
                        for key in ("loss", "top1", "top5", "top10")
                    )
                )
                for split in ("train", "valid", "test")
            },
            "relation": relation_splits,
        }
        l5_test = relation_splits["test"]["levels"][-1]
        print(
            f"[rq2mg:evaluate] {group} {space} "
            f"rel={bool(stats['relation_supervision'])} "
            f"testL5 fine/coarse/inter="
            f"{l5_test['distance_means_normalized']['fine_same']:.4f}/"
            f"{l5_test['distance_means_normalized']['coarse_same_cross_fine']:.4f}/"
            f"{l5_test['distance_means_normalized']['inter_coarse']:.4f} "
            f"joint={l5_test['order_probabilities']['joint_triple_order']:.4f} "
            f"purity={l5_test['coarse_neighbor_purity_at_10']:.4f}/"
            f"{l5_test['fine_neighbor_purity_at_10']:.4f} "
            f"validR10={ranking['valid']['top10']:.6f} "
            f"testR10={ranking['test']['top10']:.6f}",
            flush=True,
        )
    output = {
        "schema": "genrec.rq2.multigranularity_geometry.results/1",
        "dataset": "Amazon_2018_Instruments",
        "protocol": {
            "groups": GROUP_SPECS,
            "independent_evaluation": (
                "valid.parquet and test.parquet relation hierarchies are "
                "built solely from held-out interactions and used only for "
                "evaluation; train.parquet hierarchy supervises C/D only"
            ),
            "metrics": (
                "original Experiment-2 relation_levels diagnostics: raw and "
                "global-mean-normalized fine/coarse/inter mean distances, "
                "pairwise and joint ordering probabilities, coarse/fine "
                "neighbor purity@10; plus next-item top1/5/10 ranking"
            ),
        },
        "manifest": manifest,
        "hierarchies": {
            split: {
                "item_count": int(len(hierarchies[split]["item_ids"])),
                "labels_shape": list(hierarchies[split]["labels"].shape),
                "thresholds": [
                    float(x) for x in hierarchies[split]["thresholds"]
                ],
            }
            for split in ("train", "valid", "test")
        },
        "groups": groups,
    }
    out_path = OUT_DIR / "geometry_results.json"
    out_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[rq2mg:evaluate] wrote {out_path}", flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("prepare")
    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--group", required=True, choices=sorted(GROUP_SPECS))
    train_parser.add_argument("--device", default="cuda:0")
    subparsers.add_parser("evaluate")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare_relation_data()
    elif args.command == "train":
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        run_group(args.group, device=device)
    elif args.command == "evaluate":
        evaluate_all_groups()
    else:
        raise RuntimeError(args.command)


if __name__ == "__main__":
    main()
