#!/usr/bin/env python3.10
"""Experiment 3: multi-scale branching growth of the prediction relation.

For the primary high-support item set, hierarchical average-linkage partitions
are read at a descending sequence of distance thresholds (coarse to fine).
We measure group/subgroup counts, parent-to-child branching factors, split
fractions, and item-level refinement depth, and compare against:
  * transition-shuffle null matrices (degree/marginal matched, no source signal)
  * distance-permutation null matrices (exact distance histogram, random pair
    assignment).
"""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fcluster

from tools.research.prediction_geometry import core as C


OUTPUT_DIR = C.REPO_ROOT / "results" / "research" / "prediction_geometry"
OUTPUT_JSON = OUTPUT_DIR / "experiment3_results.json"

PRIMARY_SUPPORT_MIN = 50
DISTANCE_THRESHOLDS_COARSE_TO_FINE = (
    0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.92, 0.90, 0.85, 0.80
)
NULL_REPLICATES = 5
TRANSITION_NULL_SEED_BASE = 5100
PERMUTATION_NULL_SEED_BASE = 5200


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _distance_permutation(D: np.ndarray, seed: int) -> np.ndarray:
    n = D.shape[0]
    iu, ju = np.triu_indices(n, 1)
    values = D[iu, ju].astype(np.float32)
    rng = np.random.default_rng(int(seed))
    shuffled = values[rng.permutation(len(values))]
    out = np.zeros_like(D, dtype=np.float32)
    out[iu, ju] = shuffled
    out[ju, iu] = shuffled
    return out


def hierarchy_profile(
    D: np.ndarray,
    thresholds: tuple[float, ...] = DISTANCE_THRESHOLDS_COARSE_TO_FINE,
) -> dict[str, Any]:
    """Average-linkage multi-threshold hierarchy statistics for one distance matrix."""
    n = D.shape[0]
    Z = C.linkage_from_distance(D)
    labels_by_level: list[np.ndarray] = []
    level_records: list[dict[str, Any]] = []
    for threshold in thresholds:
        labels = fcluster(Z, t=float(threshold), criterion="distance").astype(np.int64)
        labels_by_level.append(labels)
        _, counts = np.unique(labels, return_counts=True)
        counts = np.sort(counts)[::-1]
        level_records.append(
            {
                "distance_threshold": float(threshold),
                "similarity_threshold": float(1.0 - float(threshold)),
                "n_groups": int(len(counts)),
                "n_nontrivial_groups": int((counts >= 2).sum()),
                "n_singletons": int((counts == 1).sum()),
                "max_group_size": int(counts[0]) if len(counts) else 0,
                "largest_group_fraction": float(counts[0] / n) if len(counts) else 0.0,
                "mean_group_size": float(counts.mean()) if len(counts) else 0.0,
            }
        )
    transition_records: list[dict[str, Any]] = []
    item_split_counts = np.zeros(n, dtype=np.int64)
    item_cluster_changes = np.zeros(n, dtype=np.int64)
    for level in range(len(thresholds) - 1):
        coarse_labels = labels_by_level[level]
        fine_labels = labels_by_level[level + 1]
        parent_to_children: dict[int, set[int]] = defaultdict(set)
        for p, c in zip(coarse_labels.tolist(), fine_labels.tolist()):
            parent_to_children[p].add(c)
        child_counts = np.asarray(
            [len(children) for children in parent_to_children.values()],
            dtype=np.int64,
        )
        splitting_parent_ids = [
            parent for parent, children in parent_to_children.items()
            if len(children) >= 2
        ]
        splitting_children = np.asarray(
            [len(parent_to_children[p]) for p in splitting_parent_ids],
            dtype=np.int64,
        )
        # Item-level refinement depth: count split transitions along each item's
        # coarse-to-fine cluster path.
        split_parent_set = set(splitting_parent_ids)
        item_has_split = np.asarray(
            [int(parent) in split_parent_set for parent in coarse_labels.tolist()],
            dtype=np.int64,
        )
        item_split_counts += item_has_split
        item_cluster_changes += (coarse_labels != fine_labels).astype(np.int64)
        transition_records.append(
            {
                "coarse_threshold": float(thresholds[level]),
                "fine_threshold": float(thresholds[level + 1]),
                "n_parent_groups": int(len(parent_to_children)),
                "n_child_groups": int(len(np.unique(fine_labels))),
                "n_subgroups_total": int(len(np.unique(fine_labels))),
                "n_splitting_parents": int(len(splitting_parent_ids)),
                "fraction_splitting_parents": float(
                    len(splitting_parent_ids) / max(len(parent_to_children), 1)
                ),
                "branching_factor_all_mean": float(child_counts.mean()),
                "branching_factor_all_median": float(np.median(child_counts)),
                "branching_factor_all_max": int(child_counts.max()),
                "branching_factor_splitting_mean": float(
                    splitting_children.mean() if len(splitting_children) else 0.0
                ),
                "branching_factor_splitting_median": float(
                    np.median(splitting_children) if len(splitting_children) else 0.0
                ),
                "branching_factor_splitting_max": int(
                    splitting_children.max() if len(splitting_children) else 0
                ),
                "fraction_items_in_splitting_groups": float(item_has_split.mean()),
            }
        )
    return {
        "levels": level_records,
        "transitions": transition_records,
        "summary": {
            "mean_item_refinement_depth": float(item_split_counts.mean()),
            "median_item_refinement_depth": float(np.median(item_split_counts)),
            "max_item_refinement_depth": int(item_split_counts.max()),
            "mean_item_cluster_changes": float(item_cluster_changes.mean()),
            "max_item_cluster_changes": int(item_cluster_changes.max()),
            "mean_branching_all_over_transitions": float(
                np.mean([r["branching_factor_all_mean"] for r in transition_records])
            ),
            "mean_branching_splitting_over_transitions": float(
                np.mean(
                    [
                        r["branching_factor_splitting_mean"]
                        for r in transition_records
                    ]
                )
            ),
            "mean_fraction_splitting_parents": float(
                np.mean(
                    [r["fraction_splitting_parents"] for r in transition_records]
                )
            ),
        },
    }


def _aggregate_null_profiles(
    profiles: list[dict[str, Any]],
) -> dict[str, Any]:
    level_keys = list(profiles[0]["levels"][0].keys())
    transition_keys = list(profiles[0]["transitions"][0].keys())
    summary_keys = list(profiles[0]["summary"].keys())

    def mean_std_by_key(
        key: str, collection: str
    ) -> list[dict[str, float]]:
        rows = []
        length = len(profiles[0][collection])
        for index in range(length):
            values = np.asarray(
                [profile[collection][index][key] for profile in profiles],
                dtype=np.float64,
            )
            row = {}
            if key in ("distance_threshold", "similarity_threshold",
                       "coarse_threshold", "fine_threshold"):
                row[key] = float(values[0])
            row["mean"] = float(values.mean())
            row["std"] = float(values.std())
            row["min"] = float(values.min())
            row["max"] = float(values.max())
            rows.append(row)
        return rows

    levels = []
    for index in range(len(profiles[0]["levels"])):
        row = {"distance_threshold": float(profiles[0]["levels"][index]["distance_threshold"]),
               "similarity_threshold": float(profiles[0]["levels"][index]["similarity_threshold"])}
        for key in level_keys:
            if key in ("distance_threshold", "similarity_threshold"):
                continue
            vals = np.asarray(
                [p["levels"][index][key] for p in profiles], dtype=np.float64
            )
            row[key] = {"mean": float(vals.mean()), "std": float(vals.std())}
        levels.append(row)
    transitions = []
    for index in range(len(profiles[0]["transitions"])):
        row = {
            "coarse_threshold": float(profiles[0]["transitions"][index]["coarse_threshold"]),
            "fine_threshold": float(profiles[0]["transitions"][index]["fine_threshold"]),
        }
        for key in transition_keys:
            if key in ("coarse_threshold", "fine_threshold"):
                continue
            vals = np.asarray(
                [p["transitions"][index][key] for p in profiles], dtype=np.float64
            )
            row[key] = {"mean": float(vals.mean()), "std": float(vals.std())}
        transitions.append(row)
    summary = {}
    for key in summary_keys:
        vals = np.asarray([p["summary"][key] for p in profiles], dtype=np.float64)
        summary[key] = {"mean": float(vals.mean()), "std": float(vals.std())}
    return {"levels": levels, "transitions": transitions, "summary": summary}


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()
    events = C.load_training_events()
    src, dst, _users = C.extract_transitions(events)
    pair_counts, out_degree, _in_degree = C.count_transitions(src, dst)
    items = C.support_items(out_degree, PRIMARY_SUPPORT_MIN)
    D_real = C.jsd_distance_matrix(items, pair_counts)
    print(
        f"[exp3] n_items={len(items)} n_pairs={len(items)*(len(items)-1)//2}",
        flush=True,
    )
    observed = hierarchy_profile(D_real)
    transition_profiles = []
    for rep in range(1, NULL_REPLICATES + 1):
        counts_null = C.null_shuffled_counts(
            src, dst, TRANSITION_NULL_SEED_BASE + rep
        )
        D_null = C.jsd_distance_matrix(items, counts_null)
        transition_profiles.append(hierarchy_profile(D_null))
        print(f"[exp3] transition null replicate {rep}/{NULL_REPLICATES}", flush=True)
    permutation_profiles = []
    for rep in range(1, NULL_REPLICATES + 1):
        D_perm = _distance_permutation(
            D_real, PERMUTATION_NULL_SEED_BASE + rep
        )
        permutation_profiles.append(hierarchy_profile(D_perm))
        print(f"[exp3] permutation null replicate {rep}/{NULL_REPLICATES}", flush=True)
    results = {
        "experiment": "exp3_multiscale_branching_growth",
        "dataset": "Amazon-2018 Instruments",
        "support_min_out_degree": PRIMARY_SUPPORT_MIN,
        "n_items": int(len(items)),
        "n_pairs": int(len(items) * (len(items) - 1) // 2),
        "thresholds_coarse_to_fine": list(DISTANCE_THRESHOLDS_COARSE_TO_FINE),
        "observed": observed,
        "transition_shuffle_null": {
            "replicates": NULL_REPLICATES,
            "profile": _aggregate_null_profiles(transition_profiles),
        },
        "distance_permutation_null": {
            "replicates": NULL_REPLICATES,
            "profile": _aggregate_null_profiles(permutation_profiles),
        },
        "runtime_seconds": float(time.time() - started),
    }
    OUTPUT_JSON.write_text(
        json.dumps(_jsonable(results), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"[exp3] wrote {OUTPUT_JSON} in {results['runtime_seconds']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
