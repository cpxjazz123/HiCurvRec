#!/usr/bin/env python3.10
"""Experiment 1: prediction-relation structure and sparsity controls.

No RQ-VAE, SID or Stage3 involvement. Primary support set: items with at least
50 outgoing training transitions (out-degree); thresholds 20 and 100 are
sensitivity checks. Writes JSON evidence to results/research/prediction_geometry/.
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr

from tools.research.prediction_geometry import core as C


HERE = Path(__file__).resolve().parent
OUTPUT_DIR = C.REPO_ROOT / "results" / "research" / "prediction_geometry"
OUTPUT_JSON = OUTPUT_DIR / "experiment1_results.json"

PRIMARY_SUPPORT_MIN = 50
SUPPORT_SENSITIVITY = (20, 50, 100)
HELDOUT_THRESHOLDS = (5, 10, 20, 50, 100)
NEIGHBOR_RADII = (0.80, 0.85, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99)
CLUSTER_THRESHOLDS = (0.85, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99)
NULL_REPS_PRIMARY = 5
NULL_REPS_SENSITIVITY = 3
GROMOV_SAMPLES = 200_000
GROMOV_TOP_K = 10
SMOOTH_MU = 20.0
BOOTSTRAP_SAMPLES = 1000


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


def _mean_std(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std": float(array.std()),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def heldout_fidelity_tables(
    pair_counts: Counter[tuple[int, int]],
    out_degree: Counter[int],
    heldout: dict[str, tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    rows_by_anchor: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for (a, b), count in pair_counts.items():
        rows_by_anchor[int(a)].append((int(b), int(count)))
    rank_maps: dict[int, dict[int, int]] = {}
    for anchor, entries in rows_by_anchor.items():
        ordered = sorted(entries, key=lambda pair: (-pair[1], pair[0]))
        rank_maps[anchor] = {target: rank for rank, (target, _) in enumerate(ordered, 1)}

    table: dict[str, Any] = {"thresholds": {}, "by_split": {}}
    for threshold in HELDOUT_THRESHOLDS:
        table["thresholds"][str(threshold)] = {
            "n_support_items": int(sum(1 for value in out_degree.values() if value >= threshold))
        }
    for split, (anchors, targets) in heldout.items():
        total_events = len(anchors)
        split_rows: dict[str, Any] = {"total_events": int(total_events)}
        for threshold in HELDOUT_THRESHOLDS:
            anchor_list = anchors.tolist()
            target_list = targets.tolist()
            selected = [
                (int(a), int(t))
                for a, t in zip(anchor_list, target_list)
                if out_degree.get(int(a), 0) >= threshold
            ]
            n_events = len(selected)
            coverage = 0
            hits = {1: 0, 5: 0, 10: 0, 20: 0}
            for a, t in selected:
                rank = rank_maps.get(a, {}).get(t)
                if rank is None:
                    continue
                coverage += 1
                for k in hits:
                    if rank <= k:
                        hits[k] += 1
            split_rows[str(threshold)] = {
                "n_events": int(n_events),
                "fraction_of_split_events": float(n_events / max(total_events, 1)),
                "target_coverage": float(coverage / max(n_events, 1)),
                "recall_at_1": float(hits[1] / max(n_events, 1)),
                "recall_at_5": float(hits[5] / max(n_events, 1)),
                "recall_at_10": float(hits[10] / max(n_events, 1)),
                "recall_at_20": float(hits[20] / max(n_events, 1)),
            }
        table["by_split"][split] = split_rows
    return table


def null_geometry_summary(
    items: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    *,
    replicates: int,
    seed: int,
    keep_matrices: bool = False,
) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    records: list[dict[str, Any]] = []
    matrices: list[np.ndarray] = []
    for rep in range(int(replicates)):
        pair_counts_null = C.null_shuffled_counts(src, dst, seed + rep * 17)
        D_null = C.jsd_distance_matrix(items, pair_counts_null)
        stats = C.distance_quantiles(D_null)
        delta = C.gromov_delta_stats(
            D_null,
            samples=GROMOV_SAMPLES,
            top_k=GROMOV_TOP_K,
            seed=C.SEED + rep,
        )
        records.append(
            {
                "replicate": rep,
                "mean_distance": stats["mean"],
                "median_distance": stats["median"],
                "diameter": stats["diameter"],
                "fraction_at_one": stats["fraction_at_one"],
                "delta_refined_max": delta["refined_max"],
                "delta_refined_rel_max": delta["refined_rel_max"],
            }
        )
        if keep_matrices:
            matrices.append(D_null)
    return records, matrices


def motif_comparison(
    events: list[C.TrainingEvent],
    items: np.ndarray,
    D: np.ndarray,
) -> dict[str, Any]:
    t0 = time.time()
    prefix_graph = C.build_prefix_graph(events, C.N_ITEMS)
    weights = C.motif_edge_weights(prefix_graph)
    motif_seconds = time.time() - t0
    local_index = {int(item): row for row, item in enumerate(items)}
    n_items = len(items)
    all_values = D[np.triu_indices(n_items, 1)].astype(np.float64)
    sorted_all = np.sort(all_values)
    output: dict[str, Any] = {
        "prefix_graph_edges": int(prefix_graph.nnz // 2),
        "motif_edge_weight_seconds": float(motif_seconds),
        "motifs": {},
    }
    top_sets: dict[str, set[int]] = {}
    for name in C.MOTIF_NAMES:
        matrix = weights[name].tocsr()
        edges_i: list[int] = []
        edges_j: list[int] = []
        edge_weights: list[float] = []
        for i, global_item in enumerate(items.tolist()):
            start, end = matrix.indptr[global_item], matrix.indptr[global_item + 1]
            for neighbor, weight in zip(
                matrix.indices[start:end], matrix.data[start:end]
            ):
                j = local_index.get(int(neighbor))
                if j is not None and j > i:
                    edges_i.append(i)
                    edges_j.append(j)
                    edge_weights.append(float(weight))
        edge_i = np.asarray(edges_i, dtype=np.int64)
        edge_j = np.asarray(edges_j, dtype=np.int64)
        edge_weight = np.asarray(edge_weights, dtype=np.float64)
        record: dict[str, Any] = {
            "n_edges_inside_support": int(len(edge_i)),
            "edge_fraction_of_all_pairs": float(
                len(edge_i) / max(len(all_values), 1)
            ),
        }
        if len(edge_i) > 0:
            edge_d = D[edge_i, edge_j].astype(np.float64)
            percentiles = np.searchsorted(sorted_all, edge_d, side="right") / len(
                sorted_all
            )
            rho, pvalue = spearmanr(np.log1p(edge_weight), -edge_d)
            record.update(
                {
                    "mean_prediction_distance_on_motif_edges": float(edge_d.mean()),
                    "median_prediction_distance_on_motif_edges": float(
                        np.median(edge_d)
                    ),
                    "mean_all_prediction_distance": float(all_values.mean()),
                    "mean_distance_percentile_on_motif_edges": float(
                        percentiles.mean()
                    ),
                    "fraction_motif_edges_below_0.95": float(
                        np.mean(edge_d < 0.95)
                    ),
                    "fraction_all_pairs_below_0.95": float(
                        np.mean(all_values < 0.95)
                    ),
                    "spearman_log1p_motif_weight_vs_minus_distance": float(rho),
                    "spearman_pvalue": float(pvalue),
                }
            )
            degree = np.zeros(n_items, dtype=np.float64)
            np.add.at(degree, edge_i, edge_weight)
            np.add.at(degree, edge_j, edge_weight)
            top_n = max(1, int(math.ceil(0.25 * n_items)))
            top_idx = np.argsort(-degree, kind="stable")[:top_n]
            top_set = set(int(x) for x in top_idx.tolist())
            top_sets[name] = top_set
            D_top = D[np.ix_(top_idx, top_idx)]
            delta_top = C.gromov_delta_stats(
                D_top,
                samples=100_000,
                top_k=GROMOV_TOP_K,
                seed=C.SEED,
            )
            growth_top = C.neighborhood_growth(D_top, (0.90, 0.95, 0.98))
            top_values = D_top[np.triu_indices(len(top_idx), 1)].astype(np.float64)
            record.update(
                {
                    "top_quartile_n_items": int(top_n),
                    "top_quartile_mean_weighted_degree": float(
                        degree[top_idx].mean()
                    ),
                    "top_quartile_median_pair_distance": float(
                        np.median(top_values)
                    ),
                    "top_quartile_delta_refined_max": delta_top["refined_max"],
                    "top_quartile_delta_refined_rel_max": delta_top[
                        "refined_rel_max"
                    ],
                    "top_quartile_neighborhood_growth": growth_top,
                }
            )
        output["motifs"][name] = record
    overlaps: dict[str, float] = {}
    names = list(C.MOTIF_NAMES)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            left = top_sets.get(names[a], set())
            right = top_sets.get(names[b], set())
            union = left | right
            overlaps[f"{names[a]}|{names[b]}"] = float(
                len(left & right) / len(union) if union else 0.0
            )
    output["top_quartile_jaccard_overlap"] = overlaps
    return output


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print("[exp1] loading training events and held-out splits", flush=True)
    events = C.load_training_events()
    src, dst, users = C.extract_transitions(events)
    pair_counts, out_degree, in_degree = C.count_transitions(src, dst)
    heldout = {
        "valid": C.load_heldout_events(C.VALID_PATH),
        "test": C.load_heldout_events(C.TEST_PATH),
    }
    print(
        f"[exp1] users={len(events)} transitions={len(src)} "
        f"distinct_pairs={len(pair_counts)}",
        flush=True,
    )

    results: dict[str, Any] = {
        "experiment": "exp1_prediction_relation_geometry",
        "dataset": "Amazon-2018 Instruments (train/valid/test)",
        "seed": C.SEED,
        "n_items": C.N_ITEMS,
        "n_users": int(len(events)),
        "n_transitions": int(len(src)),
        "distinct_ordered_transition_pairs": int(len(pair_counts)),
        "support_thresholds_geometry": list(SUPPORT_SENSITIVITY),
        "primary_support_min_out_degree": PRIMARY_SUPPORT_MIN,
        "input_sha256": {
            "train": C.sha256_file(C.TRAIN_PATH),
            "valid": C.sha256_file(C.VALID_PATH),
            "test": C.sha256_file(C.TEST_PATH),
        },
    }

    print("[exp1] held-out fidelity vs support threshold", flush=True)
    results["heldout_target_fidelity_by_out_degree"] = heldout_fidelity_tables(
        pair_counts, out_degree, heldout
    )

    D_by_threshold: dict[int, np.ndarray] = {}
    items_by_threshold: dict[int, np.ndarray] = {}
    geometry_by_threshold: dict[str, Any] = {}
    for threshold in SUPPORT_SENSITIVITY:
        items = C.support_items(out_degree, threshold)
        items_by_threshold[threshold] = items
        print(
            f"[exp1] computing raw JSD matrix support>={threshold} n={len(items)}",
            flush=True,
        )
        D = C.jsd_distance_matrix(items, pair_counts)
        D_by_threshold[threshold] = D
        stats = C.distance_quantiles(D)
        delta = C.gromov_delta_stats(
            D,
            samples=GROMOV_SAMPLES,
            top_k=GROMOV_TOP_K,
            seed=C.SEED,
        )
        print(
            f"[exp1] threshold={threshold} distance_mean={stats['mean']:.4f} "
            f"delta_rel={delta['refined_rel_max']:.4f}",
            flush=True,
        )
        null_records, _ = null_geometry_summary(
            items,
            src,
            dst,
            replicates=(
                NULL_REPS_PRIMARY
                if threshold == PRIMARY_SUPPORT_MIN
                else NULL_REPS_SENSITIVITY
            ),
            seed=C.SEED + 500,
        )
        split = C.split_half_distances(
            items,
            src,
            dst,
            users,
            include_partitions=(threshold == PRIMARY_SUPPORT_MIN),
            include_null=(threshold == PRIMARY_SUPPORT_MIN),
            null_replicates=3,
            seed=C.SEED,
        )
        geometry_by_threshold[str(threshold)] = {
            "n_items": int(len(items)),
            "n_pairs": int(len(items) * (len(items) - 1) // 2),
            "distance_quantiles": stats,
            "gromov_delta": delta,
            "null_geometry": null_records,
            "null_delta_refined_rel_max": _mean_std(
                [record["delta_refined_rel_max"] for record in null_records]
            ),
            "null_mean_distance": _mean_std(
                [record["mean_distance"] for record in null_records]
            ),
            "null_fraction_at_one": _mean_std(
                [record["fraction_at_one"] for record in null_records]
            ),
            "split_half": split,
        }
    results["support_sensitivity_geometry"] = geometry_by_threshold

    primary_items = items_by_threshold[PRIMARY_SUPPORT_MIN]
    primary_D = D_by_threshold[PRIMARY_SUPPORT_MIN]

    print("[exp1] primary clustering and neighborhood growth", flush=True)
    primary_Z = C.linkage_from_distance(primary_D)
    observed_clusters = C.cluster_summary(primary_Z, CLUSTER_THRESHOLDS)
    null_clusters: list[list[dict[str, Any]]] = []
    null_neighbor: list[list[dict[str, float]]] = []
    # Recompute a small primary null set for curve comparisons.
    primary_null_records, primary_null_matrices = null_geometry_summary(
        primary_items,
        src,
        dst,
        replicates=NULL_REPS_PRIMARY,
        seed=C.SEED + 700,
        keep_matrices=True,
    )
    for D_null in primary_null_matrices:
        null_clusters.append(
            C.cluster_summary(C.linkage_from_distance(D_null), CLUSTER_THRESHOLDS)
        )
        null_neighbor.append(C.neighborhood_growth(D_null, NEIGHBOR_RADII))
    cluster_records = []
    for idx, record in enumerate(observed_clusters):
        cluster_records.append(
            {
                **record,
                "null_mean_n_clusters": float(
                    np.mean([rep[idx]["n_clusters"] for rep in null_clusters])
                ),
                "null_mean_n_nontrivial": float(
                    np.mean([rep[idx]["n_nontrivial"] for rep in null_clusters])
                ),
                "null_mean_largest_fraction": float(
                    np.mean([rep[idx]["largest_fraction"] for rep in null_clusters])
                ),
            }
        )
    observed_growth = C.neighborhood_growth(primary_D, NEIGHBOR_RADII)
    growth_records = []
    for idx, record in enumerate(observed_growth):
        growth_records.append(
            {
                **record,
                "null_mean_neighbors": float(
                    np.mean([rep[idx]["mean_neighbors"] for rep in null_neighbor])
                ),
            }
        )
    results["primary_multigranularity"] = {
        "threshold_clusters_average_linkage": cluster_records,
        "neighborhood_growth": growth_records,
    }

    print("[exp1] held-out pair separation", flush=True)
    results["primary_heldout_pair_separation"] = {}
    for split, (anchors, targets) in heldout.items():
        results["primary_heldout_pair_separation"][split] = (
            C.heldout_pair_separation(
                primary_D,
                primary_items,
                anchors,
                targets,
                threshold_for_density=0.95,
                bootstrap_samples=BOOTSTRAP_SAMPLES,
                seed=C.SEED,
            )
        )

    print("[exp1] Dirichlet-smoothed sensitivity (mu=20)", flush=True)
    global_marginal = np.zeros(C.N_ITEMS, dtype=np.float64)
    total_transitions = float(len(src))
    for target_item, count in in_degree.items():
        global_marginal[int(target_item)] = float(count) / total_transitions
    smoothed_P = C.smoothed_probability_matrix(
        primary_items, pair_counts, global_marginal, SMOOTH_MU
    )
    smoothed_D = C.jsd_distance_matrix_from_dense(smoothed_P)
    smoothed_stats = C.distance_quantiles(smoothed_D)
    smoothed_delta = C.gromov_delta_stats(
        smoothed_D,
        samples=GROMOV_SAMPLES,
        top_k=GROMOV_TOP_K,
        seed=C.SEED,
    )
    smoothed_null_records = []
    for rep in range(2):
        null_counts = C.null_shuffled_counts(src, dst, C.SEED + 900 + rep)
        null_P = C.smoothed_probability_matrix(
            primary_items, null_counts, global_marginal, SMOOTH_MU
        )
        null_D = C.jsd_distance_matrix_from_dense(null_P)
        null_delta = C.gromov_delta_stats(
            null_D,
            samples=GROMOV_SAMPLES,
            top_k=GROMOV_TOP_K,
            seed=C.SEED + rep,
        )
        smoothed_null_records.append(
            {
                "replicate": rep,
                "mean_distance": C.distance_quantiles(null_D)["mean"],
                "delta_refined_rel_max": null_delta["refined_rel_max"],
            }
        )
    # Smoothed split-half correlation (observed).
    unique_users = np.unique(users)
    rng = np.random.default_rng(C.SEED)
    order = rng.permutation(unique_users)
    half = len(order) // 2
    user_set_a = set(int(x) for x in order[:half])
    member_a = np.asarray([int(u) in user_set_a for u in users], dtype=bool)
    counts_a = Counter(zip(src[member_a].tolist(), dst[member_a].tolist()))
    counts_b = Counter(zip(src[~member_a].tolist(), dst[~member_a].tolist()))
    P_a = C.smoothed_probability_matrix(
        primary_items, counts_a, global_marginal, SMOOTH_MU
    )
    P_b = C.smoothed_probability_matrix(
        primary_items, counts_b, global_marginal, SMOOTH_MU
    )
    D_a = C.jsd_distance_matrix_from_dense(P_a)
    D_b = C.jsd_distance_matrix_from_dense(P_b)
    upper = np.triu_indices(len(primary_items), 1)
    smoothed_heldout = {}
    for split, (anchors, targets) in heldout.items():
        smoothed_heldout[split] = C.heldout_pair_separation(
            smoothed_D,
            primary_items,
            anchors,
            targets,
            threshold_for_density=0.95,
            bootstrap_samples=BOOTSTRAP_SAMPLES,
            seed=C.SEED,
        )
    results["smoothed_sensitivity"] = {
        "mu": SMOOTH_MU,
        "global_marginal": "empirical next-item marginal over all training transitions",
        "distance_quantiles": smoothed_stats,
        "gromov_delta": smoothed_delta,
        "null_geometry": smoothed_null_records,
        "null_delta_refined_rel_max": _mean_std(
            [r["delta_refined_rel_max"] for r in smoothed_null_records]
        ),
        "split_half_pearson": float(
            pearsonr(D_a[upper].astype(np.float64), D_b[upper].astype(np.float64))[0]
        ),
        "split_half_spearman": float(
            spearmanr(D_a[upper].astype(np.float64), D_b[upper].astype(np.float64))[0]
        ),
        "heldout_pair_separation": smoothed_heldout,
    }

    print("[exp1] motif-conditioned geometry", flush=True)
    results["motif_geometry_primary_support"] = motif_comparison(
        events, primary_items, primary_D
    )

    results["runtime_seconds"] = float(time.time() - started)
    OUTPUT_JSON.write_text(
        json.dumps(_jsonable(results), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[exp1] wrote {OUTPUT_JSON} in {results['runtime_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
