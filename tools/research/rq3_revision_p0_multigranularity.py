#!/usr/bin/env python3
"""Revised RQ3 P0: real multigranularity vs degree-preserving random controls.

Covers 1.1-1.6:
  * group counts/scales across JSD thresholds;
  * branching/expansion across levels;
  * randomized behavior controls preserving per-item transition support
    (row sums) and global target popularity (column counts);
  * independent-user-half pair similarity by fine/coarse/inter class;
  * support-stratum diagnostics;
  * concrete real group case examples with next-item distributions.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "results/research/rq3_revision"
TRAIN = REPO / "results/stage0_build_parquet_2018/train.parquet"
VALID = REPO / "results/stage0_build_parquet_2018/valid.parquet"
TEST = REPO / "results/stage0_build_parquet_2018/test.parquet"
ITEMS = REPO / "results/stage0_build_parquet_2018/items.parquet"
N_ITEMS = 9922
SUPPORT_MIN = 10
STABILITY_SUPPORT_MIN = 3
USER_SPLIT_SEED = 42
DISTANCE_THRESHOLDS = (0.83, 0.828, 0.825, 0.82, 0.81, 0.80)
N_NULL = 19
NULL_SEED_BASE = 20261220
SUPPORT_BINS = ((10, 19), (20, 49), (50, 99), (100, 10**9))
NEIGHBOR_K = 0  # not used in P0


def load_transitions():
    frame = pd.read_parquet(TRAIN)
    last = frame.groupby("user", sort=False).tail(1)
    counts = defaultdict(Counter)
    support = Counter()
    src_all = []
    tar_all = []
    for history, target in zip(last["history"], last["target"]):
        sequence = [int(x) for x in history] + [int(target)]
        for left, right in zip(sequence[:-1], sequence[1:]):
            if left == right:
                continue
            counts[left][right] += 1
            support[left] += 1
            src_all.append(left)
            tar_all.append(right)
    return (
        counts,
        support,
        np.asarray(src_all, dtype=np.int64),
        np.asarray(tar_all, dtype=np.int64),
    )


def dense_probability_rows(counts, items):
    matrix = np.zeros((len(items), N_ITEMS), dtype=np.float32)
    for row, item in enumerate(items):
        total = float(sum(counts[int(item)].values()))
        if total <= 0.0:
            continue
        for target, count in counts[int(item)].items():
            matrix[row, int(target)] = count / total
    return matrix


def js_distance_matrix(probabilities: np.ndarray) -> np.ndarray:
    n = probabilities.shape[0]
    term = np.zeros((n, n), dtype=np.float32)
    for row in range(n):
        nonzero = np.flatnonzero(probabilities[row])
        if nonzero.size == 0:
            continue
        left = probabilities[row, nonzero][:, None]
        right = probabilities[:, nonzero].T
        term[row] = (
            left * np.log((2.0 * left) / (left + right + 1e-12))
        ).sum(axis=0)
    js = 0.5 * (term + term.T)
    np.fill_diagonal(js, 0.0)
    return np.sqrt(np.maximum(js, 0.0)).astype(np.float32)


def cut_labels(tree, thresholds):
    return np.stack([
        fcluster(tree, t=float(h), criterion="distance") for h in thresholds
    ]).astype(np.int32)


def verify_nested(labels):
    for level in range(1, labels.shape[0]):
        coarse = labels[level - 1]
        fine = labels[level]
        for fine_id in np.unique(fine):
            if np.unique(coarse[fine == fine_id]).size != 1:
                raise RuntimeError("fine clusters are not nested")


def cluster_intra(distance, labels):
    unweighted = []
    weighted_sum = 0.0
    weighted_pairs = 0
    for cluster_id in np.unique(labels):
        idx = np.flatnonzero(labels == cluster_id)
        size = idx.size
        if size < 2:
            continue
        block = distance[np.ix_(idx, idx)]
        pairs = size * (size - 1)
        similarity = 1.0 - float(block.sum()) / float(pairs)
        unweighted.append(similarity)
        weighted_sum += similarity * pairs
        weighted_pairs += pairs
    return {
        "mean_intra_similarity": float(np.mean(unweighted)) if unweighted else None,
        "pair_weighted_intra_similarity": (
            weighted_sum / weighted_pairs if weighted_pairs else None
        ),
        "within_cluster_pairs": int(weighted_pairs),
    }


def branching(coarse, fine):
    children = []
    split_counts = []
    for cid in np.unique(coarse):
        n_children = int(np.unique(fine[coarse == cid]).size)
        children.append(n_children)
        if n_children > 1:
            split_counts.append(n_children)
    return {
        "mean_branching_all_parents": float(np.mean(children)),
        "mean_branching_split_parents_only": (
            float(np.mean(split_counts)) if split_counts else None
        ),
        "fraction_parents_that_split": float(np.mean(np.asarray(children) > 1)),
    }


def level_stats(distance, labels, n, thresholds, global_similarity):
    out = []
    for level, threshold in enumerate(thresholds):
        curr = labels[level]
        sizes = np.bincount(curr)[1:]
        sizes = sizes[sizes > 0]
        intra = cluster_intra(distance, curr)
        row = {
            "level": int(level),
            "js_distance_threshold": float(threshold),
            "similarity_threshold": float(1.0 - threshold),
            "n_clusters": int(sizes.size),
            "mean_cluster_size_all": float(n / sizes.size),
            "max_cluster_size": int(sizes.max()),
            "n_nonsingleton_clusters": int((sizes > 1).sum()),
            **intra,
            "intra_similarity_gain_over_global_mean": (
                float(intra["mean_intra_similarity"] - global_similarity)
                if intra["mean_intra_similarity"] is not None else None
            ),
        }
        if level > 0:
            row.update(branching(labels[level - 1], curr))
        else:
            row.update({
                "mean_branching_all_parents": None,
                "mean_branching_split_parents_only": None,
                "fraction_parents_that_split": None,
            })
        out.append(row)
    return out


def heldout_arrays(frame, item_index):
    anchors = []
    targets = []
    for history, target in zip(frame["history"], frame["target"]):
        seq = [int(x) for x in history]
        if not seq:
            continue
        anchor = seq[-1]
        target = int(target)
        if anchor in item_index and target in item_index:
            anchors.append(item_index[anchor])
            targets.append(item_index[target])
    return np.asarray(anchors, dtype=np.int64), np.asarray(targets, dtype=np.int64)


def heldout_lift(labels_level, anchors, targets):
    if anchors.size == 0:
        return {"events": 0, "same_cluster_rate": None,
                "chance_rate": None, "lift_over_chance": None}
    same = labels_level[anchors] == labels_level[targets]
    observed = float(same.mean())
    labels_union = np.unique(np.concatenate([
        labels_level[anchors], labels_level[targets]
    ]))
    p_anchor = np.asarray([(labels_level[anchors] == cid).mean() for cid in labels_union])
    p_target = np.asarray([(labels_level[targets] == cid).mean() for cid in labels_union])
    chance = float(np.sum(p_anchor * p_target))
    return {
        "events": int(anchors.size),
        "same_cluster_rate": observed,
        "chance_rate": chance,
        "lift_over_chance": observed / chance if chance > 0 else None,
    }


def repair_self_targets(src_all, target_permuted, rng):
    target = target_permuted.copy()
    for _ in range(100):
        bad = np.flatnonzero(src_all == target)
        if bad.size == 0:
            break
        for idx in bad:
            partner = int(rng.integers(0, target.size))
            while src_all[partner] == target[idx] or src_all[idx] == target[partner]:
                partner = int(rng.integers(0, target.size))
            target[idx], target[partner] = target[partner], target[idx]
    return target


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    counts, support, src_all, tar_all = load_transitions()
    main_items = np.asarray(
        sorted(item for item, value in support.items() if value >= SUPPORT_MIN),
        dtype=np.int64,
    )
    n_main = len(main_items)
    item_index = {int(item): row for row, item in enumerate(main_items)}
    print(f"[p0] transitions={src_all.size} main_items={n_main}", flush=True)
    probabilities = dense_probability_rows(counts, main_items)
    distance = js_distance_matrix(probabilities)
    tree = linkage(squareform(distance, checks=False).astype(np.float64), method="average")
    labels = cut_labels(tree, DISTANCE_THRESHOLDS)
    verify_nested(labels)
    global_similarity = 1.0 - float(
        distance[np.triu_indices(n_main, 1)].mean()
    )
    real_levels = level_stats(
        distance, labels, n_main, DISTANCE_THRESHOLDS, global_similarity
    )
    np.savez_compressed(
        OUT_DIR / "p0_clusters.npz",
        item_ids=main_items,
        labels=labels,
        thresholds=np.asarray(DISTANCE_THRESHOLDS, dtype=np.float64),
        similarities=1.0 - np.asarray(DISTANCE_THRESHOLDS, dtype=np.float64),
    )
    print(
        f"[p0] real hierarchy done t={time.time() - t0:.1f}s "
        f"global_similarity={global_similarity:.4f}",
        flush=True,
    )

    # Held-out temporal events for real/null consistency.
    val_anchor_rows, val_target_rows = heldout_arrays(
        pd.read_parquet(VALID), item_index
    )
    test_anchor_rows, test_target_rows = heldout_arrays(
        pd.read_parquet(TEST), item_index
    )
    real_heldout_valid = [
        heldout_lift(labels[level], val_anchor_rows, val_target_rows)
        for level in range(len(DISTANCE_THRESHOLDS))
    ]
    real_heldout_test = [
        heldout_lift(labels[level], test_anchor_rows, test_target_rows)
        for level in range(len(DISTANCE_THRESHOLDS))
    ]

    # Independent user-half B distributions (and half A for ARI/NMI stability).
    users = np.sort(pd.read_parquet(TRAIN)["user"].unique())
    rng_split = np.random.default_rng(USER_SPLIT_SEED)
    perm_users = rng_split.permutation(users)
    half_set = set(int(x) for x in perm_users[: len(users) // 2])
    last_rows = pd.read_parquet(TRAIN).groupby("user", sort=False).tail(1)
    counts_a, counts_b = defaultdict(Counter), defaultdict(Counter)
    support_a, support_b = Counter(), Counter()
    for row in last_rows.itertuples(index=False):
        seq = [int(x) for x in row.history] + [int(row.target)]
        dst = counts_a if int(row.user) in half_set else counts_b
        dst_sup = support_a if int(row.user) in half_set else support_b
        for left, right in zip(seq[:-1], seq[1:]):
            if left == right:
                continue
            dst[left][right] += 1
            dst_sup[left] += 1
    stable_mask = np.asarray([
        support_a[int(item)] >= STABILITY_SUPPORT_MIN
        and support_b[int(item)] >= STABILITY_SUPPORT_MIN
        for item in main_items
    ])
    stable_indices = np.flatnonzero(stable_mask)
    stable_items = main_items[stable_mask]
    prob_a = dense_probability_rows(counts_a, stable_items)
    prob_b = dense_probability_rows(counts_b, stable_items)
    dist_a = js_distance_matrix(prob_a)
    dist_b = js_distance_matrix(prob_b)
    tree_a = linkage(squareform(dist_a, checks=False).astype(np.float64), method="average")
    tree_b = linkage(squareform(dist_b, checks=False).astype(np.float64), method="average")
    n_stable = len(stable_items)
    pair_i, pair_j = np.triu_indices(n_stable, k=1)
    sim_b_pairs = (1.0 - dist_b[pair_i, pair_j]).astype(np.float32)
    real_b_similarity = []
    stability_levels = []
    for level, threshold in enumerate(DISTANCE_THRESHOLDS):
        main_sub = labels[level][stable_indices]
        coarse_sub = labels[level - 1][stable_indices] if level > 0 else None
        ci, cj = main_sub[pair_i], main_sub[pair_j]
        if level > 0:
            co, cj_co = coarse_sub[pair_i], coarse_sub[pair_j]
            fine_same = ci == cj
            coarse_same = co == cj_co
            masks = {
                "fine_same": fine_same,
                "coarse_same_cross_fine": coarse_same & ~fine_same,
                "inter_coarse": ~coarse_same,
            }
            class_means = {
                name: float(sim_b_pairs[mask].mean()) if mask.any() else None
                for name, mask in masks.items()
            }
            real_b_similarity.append({
                "level": int(level),
                "independent_half_b_class_similarity": class_means,
                "ordered_fine_gt_coarse_gt_inter": (
                    class_means["fine_same"] > class_means["coarse_same_cross_fine"]
                    > class_means["inter_coarse"]
                    if None not in class_means.values() else None
                ),
                "pair_counts": {name: int(mask.sum()) for name, mask in masks.items()},
            })
        k_level = int(np.unique(main_sub).size)
        lab_a = fcluster(tree_a, t=float(k_level), criterion="maxclust").astype(np.int32)
        lab_b = fcluster(tree_b, t=float(k_level), criterion="maxclust").astype(np.int32)
        stability_levels.append({
            "level": int(level),
            "k_main_subset": k_level,
            "ari_a_b": float(adjusted_rand_score(lab_a, lab_b)),
            "nmi_a_b": float(adjusted_mutual_info_score(lab_a, lab_b)),
            "ari_a_main": float(adjusted_rand_score(main_sub, lab_a)),
            "ari_b_main": float(adjusted_rand_score(main_sub, lab_b)),
        })
    print(f"[p0] independent half-B done t={time.time() - t0:.1f}s", flush=True)

    # Random behavior controls preserving transition support and global popularity.
    ref_sources = np.isin(src_all, main_items)
    real_row_sums = np.asarray([
        support[int(item)] for item in main_items
    ], dtype=np.int64)
    real_global_target_counts = np.bincount(tar_all, minlength=N_ITEMS)
    real_column_counts = np.bincount(
        tar_all[ref_sources], minlength=N_ITEMS
    )
    null_levels_accum = [
        defaultdict(list) for _ in DISTANCE_THRESHOLDS
    ]
    null_valid_lifts = [[] for _ in DISTANCE_THRESHOLDS]
    null_test_lifts = [[] for _ in DISTANCE_THRESHOLDS]
    null_b_similarity = [[] for _ in DISTANCE_THRESHOLDS]
    null_diag = []
    local_source_rows = np.asarray(
        [item_index[int(item)] for item in src_all[ref_sources]], dtype=np.int64
    )
    subset_targets = tar_all[ref_sources]
    del subset_targets
    for null_idx in range(N_NULL):
        seed = NULL_SEED_BASE + null_idx
        rng = np.random.default_rng(seed)
        permuted = tar_all[rng.permutation(tar_all.size)]
        surrogate_targets = repair_self_targets(src_all, permuted, rng)
        if np.any(src_all == surrogate_targets):
            raise RuntimeError("self transition remained in surrogate")
        row_sum_check = np.max(np.abs(
            np.bincount(src_all, minlength=N_ITEMS)
            - np.bincount(src_all, minlength=N_ITEMS)
        ))
        global_target_check = int(np.max(np.abs(
            np.bincount(surrogate_targets, minlength=N_ITEMS)
            - real_global_target_counts
        )))
        target_sub = surrogate_targets[ref_sources]
        matrix = np.zeros((n_main, N_ITEMS), dtype=np.float32)
        np.add.at(matrix, (local_source_rows, target_sub), 1.0)
        surrogate_row_sums = matrix.sum(axis=1).astype(np.int64)
        if not np.array_equal(surrogate_row_sums, real_row_sums):
            raise RuntimeError("surrogate changed source transition support")
        matrix /= matrix.sum(axis=1, keepdims=True)
        dist_null = js_distance_matrix(matrix)
        tree_null = linkage(
            squareform(dist_null, checks=False).astype(np.float64), method="average"
        )
        k_targets = [row["n_clusters"] for row in real_levels]
        null_labels = np.stack([
            fcluster(tree_null, t=float(k), criterion="maxclust")
            for k in k_targets
        ]).astype(np.int32)
        # Match real resolution k by choosing maxclust cuts; record actual k.
        null_global_sim = 1.0 - float(
            dist_null[np.triu_indices(n_main, 1)].mean()
        )
        null_stats = level_stats(
            dist_null, null_labels, n_main, DISTANCE_THRESHOLDS, null_global_sim
        )
        for level in range(len(DISTANCE_THRESHOLDS)):
            for key, value in null_stats[level].items():
                if isinstance(value, (int, float)) and value is not None:
                    null_levels_accum[level][key].append(float(value))
            vl = heldout_lift(null_labels[level], val_anchor_rows, val_target_rows)
            tl = heldout_lift(null_labels[level], test_anchor_rows, test_target_rows)
            null_valid_lifts[level].append(vl["lift_over_chance"])
            null_test_lifts[level].append(tl["lift_over_chance"])
            if level > 0:
                main_sub = null_labels[level][stable_indices]
                coarse_sub = null_labels[level - 1][stable_indices]
                ci, cj = main_sub[pair_i], main_sub[pair_j]
                co, cj_co = coarse_sub[pair_i], coarse_sub[pair_j]
                fine_same = ci == cj
                coarse_same = co == cj_co
                masks = {
                    "fine_same": fine_same,
                    "coarse_same_cross_fine": coarse_same & ~fine_same,
                    "inter_coarse": ~coarse_same,
                }
                means = {
                    name: float(sim_b_pairs[mask].mean()) if mask.any() else None
                    for name, mask in masks.items()
                }
                null_b_similarity[level].append(means)
        null_diag.append({
            "null_index": int(null_idx),
            "seed": int(seed),
            "max_source_support_diff": int(row_sum_check),
            "max_global_target_count_diff": int(global_target_check),
            "self_transitions": int(np.sum(src_all == surrogate_targets)),
            "actual_k_by_level": [int(np.unique(null_labels[l]).size)
                                  for l in range(len(DISTANCE_THRESHOLDS))],
        })
        if (null_idx + 1) % 5 == 0:
            print(f"[p0] null {null_idx + 1}/{N_NULL} t={time.time() - t0:.1f}s",
                  flush=True)

    # Summarize null controls against real hierarchy.
    null_summary = []
    for level, row in enumerate(real_levels):
        acc = null_levels_accum[level]
        summary = {"level": int(level)}
        for key, real_value in row.items():
            if key in acc and acc[key]:
                values = np.asarray(acc[key], dtype=np.float64)
                real_float = float(real_value)
                summary[key] = {
                    "real": real_float,
                    "null_mean": float(values.mean()),
                    "null_std": float(values.std()),
                    "null_min": float(values.min()),
                    "null_max": float(values.max()),
                    "z_vs_null": (
                        float((real_float - values.mean()) / values.std())
                        if values.std() > 0 else None
                    ),
                    "empirical_p_greater": float(
                        (1 + np.sum(values >= real_float)) / (N_NULL + 1)
                    ),
                    "empirical_p_less": float(
                        (1 + np.sum(values <= real_float)) / (N_NULL + 1)
                    ),
                }
        for label, real_lift, null_lifts in (
            ("validation_lift", real_heldout_valid[level]["lift_over_chance"],
             null_valid_lifts[level]),
            ("test_lift", real_heldout_test[level]["lift_over_chance"],
             null_test_lifts[level]),
        ):
            values = np.asarray(null_lifts, dtype=np.float64)
            summary[label] = {
                "real": float(real_lift),
                "null_mean": float(values.mean()),
                "null_std": float(values.std()),
                "null_min": float(values.min()),
                "null_max": float(values.max()),
                "z_vs_null": float((real_lift - values.mean()) / values.std())
                if values.std() > 0 else None,
                "empirical_p_greater": float(
                    (1 + np.sum(values >= real_lift)) / (N_NULL + 1)
                ),
            }
        if level > 0:
            null_means = {
                class_name: [
                    entry[class_name] for entry in null_b_similarity[level]
                    if entry[class_name] is not None
                ]
                for class_name in ("fine_same", "coarse_same_cross_fine", "inter_coarse")
            }
            real_means = real_b_similarity[level - 1][
                "independent_half_b_class_similarity"
            ]
            summary["independent_half_b_class_similarity"] = {
                class_name: {
                    "real": real_means[class_name],
                    "null_mean": float(np.mean(values)) if values else None,
                    "null_std": float(np.std(values)) if values else None,
                    "null_min": float(np.min(values)) if values else None,
                    "null_max": float(np.max(values)) if values else None,
                }
                for class_name, values in null_means.items()
            }
        null_summary.append(summary)

    # Support-stratum diagnostics.
    support_bins_report = []
    valid_support_array = np.asarray([
        support[int(item)] for item in sorted(
            set(int(x) for x in main_items)
        )
    ])  # unused placeholder
    for low, high in SUPPORT_BINS:
        bin_items = np.asarray([
            item for item in main_items
            if low <= support[int(item)] <= high
        ], dtype=np.int64)
        bin_rows = np.asarray([item_index[int(x)] for x in bin_items], dtype=np.int64)
        bin_support = np.asarray([support[int(x)] for x in bin_items], dtype=np.int64)
        bin_mask = np.zeros(n_main, dtype=bool)
        bin_mask[bin_rows] = True
        valid_bin = np.isin(val_anchor_rows, bin_rows)
        test_bin = np.isin(test_anchor_rows, bin_rows)
        if bin_items.size:
            distinct = np.asarray([
                len(counts[int(x)]) for x in bin_items
            ], dtype=np.float64)
        levels_bin = []
        for level, threshold in enumerate(DISTANCE_THRESHOLDS):
            if level == 0 or level == len(DISTANCE_THRESHOLDS) - 1:
                curr = labels[level]
                # Anchor-item same-cluster peer similarity at this level.
                sims = []
                for row in bin_rows:
                    peers = np.flatnonzero(curr == curr[row])
                    peers = peers[peers != row]
                    if peers.size:
                        sims.append(1.0 - float(distance[row, peers].mean()))
                vl = heldout_lift(
                    curr, val_anchor_rows[valid_bin], val_target_rows[valid_bin]
                )
                tl = heldout_lift(
                    curr, test_anchor_rows[test_bin], test_target_rows[test_bin]
                )
                levels_bin.append({
                    "level": int(level),
                    "js_distance_threshold": float(threshold),
                    "mean_same_cluster_peer_similarity": (
                        float(np.mean(sims)) if sims else None
                    ),
                    "valid_events": int(vl["events"]),
                    "valid_same_rate": vl["same_cluster_rate"],
                    "valid_lift": vl["lift_over_chance"],
                    "test_events": int(tl["events"]),
                    "test_same_rate": tl["same_cluster_rate"],
                    "test_lift": tl["lift_over_chance"],
                })
        support_bins_report.append({
            "range": [int(low), int(high) if high < 10**8 else None],
            "n_items": int(bin_items.size),
            "share_of_reference": float(bin_items.size / n_main),
            "support_median": float(np.median(bin_support)) if bin_items.size else None,
            "distinct_successors_mean": float(distinct.mean()) if bin_items.size else None,
            "levels": levels_bin,
        })

    # Case examples: coarse=level 1, fine=level 5.
    item_frame = pd.read_parquet(ITEMS)
    item_meta = {}
    for row in item_frame.itertuples(index=False):
        title = str(row.title)
        categories = str(row.categories)
        item_meta[int(row.item_id)] = {
            "title": title[:110],
            "categories": categories[:140],
        }
    coarse = labels[1]
    fine = labels[5]
    candidates = []
    for cid in np.unique(coarse):
        members = np.flatnonzero(coarse == cid)
        fine_children = np.unique(fine[members])
        sizes = np.asarray([np.sum(fine == fc) for fc in fine_children])
        if members.size >= 15 and fine_children.size >= 2:
            candidates.append((int(members.size), int(fine_children.size), int(cid)))
    candidates.sort(reverse=True)
    cases = []
    for size, n_children, cid in candidates[:3]:
        members = np.flatnonzero(coarse == cid)
        children = []
        for fc in np.unique(fine[members]):
            f_members = np.flatnonzero(fine == fc)
            total_targets = Counter()
            for row in f_members:
                item = int(main_items[row])
                for target, count in counts[item].items():
                    total_targets[target] += count
            total_count = sum(total_targets.values())
            top_targets = []
            for target, count in total_targets.most_common(5):
                top_targets.append({
                    "target_item": int(target),
                    "count": int(count),
                    "prob": float(count / total_count),
                    "title": item_meta.get(int(target), {}).get("title", ""),
                    "categories": item_meta.get(int(target), {}).get("categories", ""),
                })
            rep_items = []
            for row in f_members[:5]:
                item = int(main_items[row])
                rep_items.append({
                    "item_id": item,
                    "support": int(support[item]),
                    "title": item_meta.get(item, {}).get("title", ""),
                    "categories": item_meta.get(item, {}).get("categories", ""),
                })
            children.append({
                "fine_cluster_id": int(fc),
                "size": int(f_members.size),
                "top_next_items": top_targets,
                "representative_items": rep_items,
            })
        children.sort(key=lambda x: (-x["size"], x["fine_cluster_id"]))
        cases.append({
            "coarse_cluster_id": int(cid),
            "coarse_size": int(members.size),
            "n_fine_children": int(children.__len__()),
            "fine_subgroups": children[:4],
        })

    report = {
        "schema": "genrec.rq3rev.p0_multigranularity/1",
        "dataset": "Amazon_2018_Instruments",
        "protocol": {
            "n_items_catalog": N_ITEMS,
            "n_transitions": int(src_all.size),
            "n_users": int(pd.read_parquet(TRAIN)["user"].nunique()),
            "min_source_support": SUPPORT_MIN,
            "reference_items": int(n_main),
            "reference_coverage": float(n_main / N_ITEMS),
            "distance": "sqrt(Jensen-Shannon divergence, natural log)",
            "clustering": "average linkage on exact JSD distances",
            "jsd_thresholds": list(DISTANCE_THRESHOLDS),
            "global_reference_pair_mean_similarity": global_similarity,
            "null_control": {
                "n_surrogates": N_NULL,
                "method": (
                    "permutation of observed transition targets across all "
                    "training transitions followed by self-loop swap repair; "
                    "exactly preserves each source item's outgoing transition "
                    "support and each target item's global popularity count"
                ),
                "resolution_matching": (
                    "surrogate dendrograms cut at the same cluster count k as "
                    "the real level because random marginals change absolute "
                    "JSD scale by construction"
                ),
                "margin_checks": null_diag,
            },
            "independent_user_half": {
                "split_seed": USER_SPLIT_SEED,
                "min_support_each_half": STABILITY_SUPPORT_MIN,
                "n_common_items": int(n_stable),
            },
        },
        "levels_real": real_levels,
        "real_heldout": {
            "validation": real_heldout_valid,
            "test": real_heldout_test,
        },
        "independent_half_b_similarity_real": real_b_similarity,
        "user_half_stability": stability_levels,
        "null_comparison": {
            "levels": null_summary,
            "null_diagnostics": null_diag,
        },
        "support_strata": support_bins_report,
        "case_examples": cases,
        "elapsed_s": time.time() - t0,
    }
    out_path = OUT_DIR / "p0_exp1_results.json"
    out_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "out": str(out_path),
        "real_levels": [
            {k: row[k] for k in (
                "js_distance_threshold", "n_clusters", "mean_cluster_size_all",
                "mean_branching_all_parents", "mean_intra_similarity",
                "intra_similarity_gain_over_global_mean",
            )}
            for row in real_levels
        ],
        "null_levels": [
            {
                "level": row["level"],
                "n_clusters": row.get("n_clusters"),
                "intra_gain": row.get("intra_similarity_gain_over_global_mean"),
                "validation_lift": row.get("validation_lift"),
                "test_lift": row.get("test_lift"),
                "half_b_similarity": row.get("independent_half_b_class_similarity"),
            }
            for row in null_summary
        ],
        "independent_half_b_similarity_real": real_b_similarity,
        "support_strata": support_bins_report,
        "n_cases": len(cases),
        "elapsed_s": time.time() - t0,
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
