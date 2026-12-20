#!/usr/bin/env python3
"""RQ3 Experiment 1: multi-granular next-item prediction associations.

Statistically estimates P(j|i) from consecutive training interactions, builds
predictive similarities with Jensen-Shannon distance, and cuts an average-
linkage hierarchy at several similarity thresholds to measure granularity,
branching, intra-cluster similarity, independent-user-half stability, and
held-out event consistency.
"""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "stage2_RQ-VAE").is_dir() and (candidate / "results").is_dir():
            return candidate
    raise FileNotFoundError("repository root not found above " + str(here))


REPO = repo_root()
OUT_DIR = REPO / "results" / "research" / "rq3_hyperbolic"
TRAIN = REPO / "results" / "stage0_build_parquet_2018" / "train.parquet"
VALID = REPO / "results" / "stage0_build_parquet_2018" / "valid.parquet"
TEST = REPO / "results" / "stage0_build_parquet_2018" / "test.parquet"
N_ITEMS = 9922
SUPPORT_MIN = 10
STABILITY_SUPPORT_MIN = 3
USER_SPLIT_SEED = 42
# Coarse -> fine Jensen-Shannon distance thresholds.  Similarity = 1 - distance.
DISTANCE_THRESHOLDS = (0.83, 0.828, 0.825, 0.82, 0.81, 0.80)
STABILITY_PAIR_SAMPLE = 300000


def load_transition_counts(frame: pd.DataFrame):
    last = frame.groupby("user", sort=False).tail(1)
    counts: dict[int, Counter] = defaultdict(Counter)
    support: Counter = Counter()
    total_transitions = 0
    for history, target in zip(last["history"], last["target"]):
        sequence = [int(item) for item in history] + [int(target)]
        for left, right in zip(sequence[:-1], sequence[1:]):
            if left == right:
                continue
            counts[left][right] += 1
            support[left] += 1
            total_transitions += 1
    return counts, support, total_transitions, last


def dense_probability_rows(
    counts: dict[int, Counter], items: np.ndarray, n_items: int = N_ITEMS
) -> np.ndarray:
    matrix = np.zeros((len(items), n_items), dtype=np.float32)
    for row, item in enumerate(items):
        total = float(sum(counts[int(item)].values()))
        if total <= 0.0:
            continue
        for target, count in counts[int(item)].items():
            matrix[row, int(target)] = count / total
    return matrix


def js_distance_matrix(probabilities: np.ndarray, label: str = "") -> np.ndarray:
    n = probabilities.shape[0]
    term = np.zeros((n, n), dtype=np.float32)
    t0 = time.time()
    for row in range(n):
        nonzero = np.flatnonzero(probabilities[row])
        if nonzero.size == 0:
            continue
        left = probabilities[row, nonzero][:, None]
        right = probabilities[:, nonzero].T
        term[row] = (
            left * np.log((2.0 * left) / (left + right + 1e-12))
        ).sum(axis=0)
        if label and row and row % 1000 == 0:
            print(f"[exp1:{label}] jsd row {row}/{n} t={time.time() - t0:.1f}s",
                  flush=True)
    js = 0.5 * (term + term.T)
    np.fill_diagonal(js, 0.0)
    return np.sqrt(np.maximum(js, 0.0)).astype(np.float32)


def cut_labels(tree: np.ndarray, thresholds) -> np.ndarray:
    labels = [fcluster(tree, t=float(threshold), criterion="distance")
              for threshold in thresholds]
    return np.stack(labels).astype(np.int32)


def verify_nested(labels: np.ndarray) -> None:
    for level in range(1, labels.shape[0]):
        coarse = labels[level - 1]
        fine = labels[level]
        for fine_id in np.unique(fine):
            parent_ids = np.unique(coarse[fine == fine_id])
            if parent_ids.size != 1:
                raise RuntimeError("fine clusters are not nested in coarse clusters")


def cluster_intra_similarity(distance: np.ndarray, labels: np.ndarray):
    unweighted = []
    weighted_sum = 0.0
    weighted_pairs = 0
    for cluster_id in np.unique(labels):
        index = np.flatnonzero(labels == cluster_id)
        size = index.size
        if size < 2:
            continue
        block = distance[np.ix_(index, index)]
        pairs = size * (size - 1)
        mean_distance = float(block.sum()) / float(pairs)
        similarity = 1.0 - mean_distance
        unweighted.append(similarity)
        weighted_sum += similarity * pairs
        weighted_pairs += pairs
    mean_unweighted = float(np.mean(unweighted)) if unweighted else None
    mean_weighted = weighted_sum / weighted_pairs if weighted_pairs else None
    return mean_unweighted, mean_weighted, int(weighted_pairs)


def branching_metrics(coarse_labels: np.ndarray, fine_labels: np.ndarray):
    children_count = []
    split_children = []
    for coarse_id in np.unique(coarse_labels):
        children = np.unique(fine_labels[coarse_labels == coarse_id])
        children_count.append(int(children.size))
        if children.size > 1:
            split_children.append(int(children.size))
    return {
        "mean_branching_all_parents": float(np.mean(children_count)),
        "mean_branching_split_parents_only": (
            float(np.mean(split_children)) if split_children else None
        ),
        "n_parent_clusters": int(len(children_count)),
        "fraction_parents_that_split": float(
            np.mean(np.asarray(children_count) > 1)
        ),
    }


def threshold_labels_from_tree(tree: np.ndarray, threshold: float):
    return fcluster(tree, t=float(threshold), criterion="distance").astype(np.int32)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    train_frame = pd.read_parquet(TRAIN)
    counts, support, total_transitions, _ = load_transition_counts(train_frame)
    main_items = np.asarray(
        sorted(item for item, count in support.items() if count >= SUPPORT_MIN),
        dtype=np.int64,
    )
    n_main = len(main_items)
    if n_main < 100:
        raise RuntimeError("too few high-support items for experiment 1")
    print(
        f"[exp1] total_train_rows={len(train_frame)} transitions={total_transitions} "
        f"main_items={n_main} support>={SUPPORT_MIN}",
        flush=True,
    )
    probabilities = dense_probability_rows(counts, main_items)
    row_sums = probabilities.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-5, rtol=0.0):
        raise RuntimeError("next-item probability rows do not sum to one")
    distance = js_distance_matrix(probabilities, "main")
    condensed = squareform(distance, checks=False).astype(np.float64)
    tree = linkage(condensed, method="average")
    labels = cut_labels(tree, DISTANCE_THRESHOLDS)
    verify_nested(labels)
    np.savez_compressed(
        OUT_DIR / "exp1_clusters.npz",
        item_ids=main_items,
        labels=labels,
        thresholds=np.asarray(DISTANCE_THRESHOLDS, dtype=np.float64),
        similarities=1.0 - np.asarray(DISTANCE_THRESHOLDS, dtype=np.float64),
    )
    print(f"[exp1] main JSD/clustering done t={time.time() - t0:.1f}s", flush=True)

    # Main granularity table.
    levels = []
    for level, threshold in enumerate(DISTANCE_THRESHOLDS):
        current_labels = labels[level]
        sizes = np.bincount(current_labels)[1:]
        nonzero_sizes = sizes[sizes > 0]
        nonsingleton = nonzero_sizes[nonzero_sizes > 1]
        intra_unweighted, intra_weighted, within_pairs = cluster_intra_similarity(
            distance, current_labels
        )
        entry = {
            "level": int(level),
            "js_distance_threshold": float(threshold),
            "similarity_threshold": float(1.0 - threshold),
            "n_clusters": int(nonzero_sizes.size),
            "n_nonsingleton_clusters": int(nonsingleton.size),
            "mean_cluster_size_all": float(n_main / nonzero_sizes.size),
            "mean_cluster_size_nonsingleton": (
                float(nonsingleton.mean()) if nonsingleton.size else None
            ),
            "max_cluster_size": int(nonzero_sizes.max()),
            "n_within_cluster_pairs": int(within_pairs),
            "mean_intra_similarity": intra_unweighted,
            "pair_weighted_intra_similarity": intra_weighted,
        }
        if level > 0:
            entry.update(branching_metrics(labels[level - 1], current_labels))
        else:
            entry.update({
                "mean_branching_all_parents": None,
                "mean_branching_split_parents_only": None,
                "n_parent_clusters": None,
                "fraction_parents_that_split": None,
            })
        levels.append(entry)
        print(
            f"[exp1] level={level} h={threshold} C={entry['n_clusters']} "
            f"mean_size={entry['mean_cluster_size_all']:.2f} "
            f"branch={entry['mean_branching_all_parents']} "
            f"intra_sim={entry['mean_intra_similarity']}",
            flush=True,
        )

    # Independent user-half stability: rebuild distributions from disjoint users.
    rng = np.random.default_rng(USER_SPLIT_SEED)
    users = np.sort(train_frame["user"].unique())
    permutation = rng.permutation(users)
    half_set = set(int(x) for x in permutation[: len(users) // 2])
    last_rows = train_frame.groupby("user", sort=False).tail(1)
    counts_a: dict[int, Counter] = defaultdict(Counter)
    counts_b: dict[int, Counter] = defaultdict(Counter)
    support_a: Counter = Counter()
    support_b: Counter = Counter()
    for row in last_rows.itertuples(index=False):
        sequence = [int(item) for item in row.history] + [int(row.target)]
        destination = counts_a if int(row.user) in half_set else counts_b
        support_dst = support_a if int(row.user) in half_set else support_b
        for left, right in zip(sequence[:-1], sequence[1:]):
            if left == right:
                continue
            destination[left][right] += 1
            support_dst[left] += 1
    stable_mask = np.asarray([
        support_a[int(item)] >= STABILITY_SUPPORT_MIN
        and support_b[int(item)] >= STABILITY_SUPPORT_MIN
        for item in main_items
    ])
    stable_items = main_items[stable_mask]
    stable_indices = np.flatnonzero(stable_mask)
    prob_a = dense_probability_rows(counts_a, stable_items)
    prob_b = dense_probability_rows(counts_b, stable_items)
    dist_a = js_distance_matrix(prob_a, "half_a")
    dist_b = js_distance_matrix(prob_b, "half_b")
    tree_a = linkage(squareform(dist_a, checks=False).astype(np.float64), method="average")
    tree_b = linkage(squareform(dist_b, checks=False).astype(np.float64), method="average")
    pair_rng = np.random.default_rng(USER_SPLIT_SEED + 1)
    n_stable = len(stable_items)
    if n_stable > 10:
        n_pairs = min(
            STABILITY_PAIR_SAMPLE,
            n_stable * (n_stable - 1) // 2,
        )
        flat = pair_rng.choice(n_stable * n_stable, size=n_pairs * 2, replace=False)
        first = flat[:n_pairs] // n_stable
        second = flat[:n_pairs] % n_stable
        keep = first != second
        first, second = first[keep], second[keep]
        pair_spearman = float(
            spearmanr(dist_a[first, second], dist_b[first, second]).statistic
        )
    else:
        pair_spearman = None
    stability_levels = []
    for level, threshold in enumerate(DISTANCE_THRESHOLDS):
        main_sub = labels[level][stable_indices]
        k_level = int(np.unique(main_sub).size)
        lab_a = fcluster(tree_a, t=float(k_level), criterion="maxclust").astype(np.int32)
        lab_b = fcluster(tree_b, t=float(k_level), criterion="maxclust").astype(np.int32)
        stability_levels.append({
            "level": int(level),
            "js_distance_threshold": float(threshold),
            "k_level_main_subset": k_level,
            "k_level_half_a_actual": int(np.unique(lab_a).size),
            "k_level_half_b_actual": int(np.unique(lab_b).size),
            "ari_half_a_vs_half_b": float(adjusted_rand_score(lab_a, lab_b)),
            "nmi_half_a_vs_half_b": float(adjusted_mutual_info_score(lab_a, lab_b)),
            "ari_half_a_vs_main_subset": float(adjusted_rand_score(main_sub, lab_a)),
            "nmi_half_a_vs_main_subset": float(adjusted_mutual_info_score(main_sub, lab_a)),
            "ari_half_b_vs_main_subset": float(adjusted_rand_score(main_sub, lab_b)),
            "nmi_half_b_vs_main_subset": float(adjusted_mutual_info_score(main_sub, lab_b)),
        })
    print(
        f"[exp1] user-half stability done n_items={n_stable} "
        f"pair_spearman={pair_spearman} t={time.time() - t0:.1f}s",
        flush=True,
    )

    # Held-out temporal event consistency on validation/test transitions.
    item_set = set(int(x) for x in main_items)
    item_index = {int(item): index for index, item in enumerate(main_items)}

    def heldout_stats(split_frame: pd.DataFrame) -> dict:
        anchor_ids = []
        target_ids = []
        for history, target in zip(split_frame["history"], split_frame["target"]):
            sequence = [int(item) for item in history]
            if not sequence:
                continue
            anchor = sequence[-1]
            target = int(target)
            if anchor in item_set and target in item_set:
                anchor_ids.append(item_index[anchor])
                target_ids.append(item_index[target])
        anchor_arr = np.asarray(anchor_ids, dtype=np.int64)
        target_arr = np.asarray(target_ids, dtype=np.int64)
        if anchor_arr.size == 0:
            return {"n_events_in_reference": 0, "levels": []}
        result_levels = []
        for level, threshold in enumerate(DISTANCE_THRESHOLDS):
            curr = labels[level]
            same = curr[anchor_arr] == curr[target_arr]
            observed = float(same.mean())
            labels_union = np.unique(np.concatenate([curr[anchor_arr], curr[target_arr]]))
            p_anchor = np.asarray([
                float((curr[anchor_arr] == cid).mean()) for cid in labels_union
            ])
            p_target = np.asarray([
                float((curr[target_arr] == cid).mean()) for cid in labels_union
            ])
            chance = float(np.sum(p_anchor * p_target))
            result_levels.append({
                "level": int(level),
                "js_distance_threshold": float(threshold),
                "same_cluster_rate": observed,
                "chance_rate": chance,
                "lift_over_chance": observed / chance if chance > 0 else None,
                "n_same_cluster_events": int(same.sum()),
            })
        return {
            "n_events_in_reference": int(anchor_arr.size),
            "levels": result_levels,
        }

    valid_stats = heldout_stats(pd.read_parquet(VALID))
    test_stats = heldout_stats(pd.read_parquet(TEST))

    # Training same-cluster rate for reference events whose source/target both
    # belong to the main reference item set.
    train_anchor = []
    train_target = []
    train_weights = []
    for source, distribution in counts.items():
        source_id = int(source)
        if source_id not in item_set:
            continue
        for target, count in distribution.items():
            target_id = int(target)
            if target_id not in item_set:
                continue
            train_anchor.append(item_index[source_id])
            train_target.append(item_index[target_id])
            train_weights.append(int(count))
    train_anchor_arr = np.asarray(train_anchor, dtype=np.int64)
    train_target_arr = np.asarray(train_target, dtype=np.int64)
    train_weights_arr = np.asarray(train_weights, dtype=np.float64)
    train_levels = []
    for level, threshold in enumerate(DISTANCE_THRESHOLDS):
        curr = labels[level]
        same = curr[train_anchor_arr] == curr[train_target_arr]
        train_levels.append({
            "level": int(level),
            "js_distance_threshold": float(threshold),
            "same_cluster_rate_weighted": float(
                (same.astype(np.float64) * train_weights_arr).sum()
                / train_weights_arr.sum()
            ),
            "n_weighted_events": int(train_weights_arr.sum()),
        })

    support_values = np.asarray(list(support.values()), dtype=np.int64)
    report = {
        "schema": "genrec.rq3.experiment1_multigranularity/1",
        "dataset": "Amazon_2018_Instruments",
        "train_sha256": __import__("hashlib").sha256(TRAIN.read_bytes()).hexdigest(),
        "valid_sha256": __import__("hashlib").sha256(VALID.read_bytes()).hexdigest(),
        "test_sha256": __import__("hashlib").sha256(TEST.read_bytes()).hexdigest(),
        "protocol": {
            "n_items_catalog": N_ITEMS,
            "min_source_support": SUPPORT_MIN,
            "transition_counting": "each user's last training row history + target, consecutive ordered pairs counted once",
            "n_transitions": int(total_transitions),
            "n_users": int(train_frame["user"].nunique()),
            "next_item_distribution": "P(j|i)=N(i->j)/sum_k N(i->k)",
            "distance": "D_pred(i,j)=sqrt(JS(P_i,P_j)), natural log base",
            "clustering": "scipy average-linkage hierarchical clustering on exact JSD distance; fcluster distance cuts",
            "distance_thresholds": [float(x) for x in DISTANCE_THRESHOLDS],
            "similarity_thresholds": [float(1.0 - x) for x in DISTANCE_THRESHOLDS],
            "reference_items": int(n_main),
            "reference_coverage_of_catalog": float(n_main / N_ITEMS),
            "reference_items_with_target_support": int(
                np.sum([int(item) in set(int(x) for x in train_frame["target"].unique())
                        for item in main_items])
            ),
            "support_quantiles": {
                "min": int(support_values.min()),
                "p50": float(np.quantile(support_values, 0.5)),
                "p90": float(np.quantile(support_values, 0.9)),
                "max": int(support_values.max()),
            },
        },
        "levels": levels,
        "user_half_stability": {
            "split": "deterministic 50/50 split of users (seed 42)",
            "min_support_each_half": STABILITY_SUPPORT_MIN,
            "n_common_items": int(n_stable),
            "pair_distance_spearman_halves": pair_spearman,
            "pair_distance_sample_size": int(min(
                STABILITY_PAIR_SAMPLE, n_stable * (n_stable - 1) // 2
            )),
            "levels": stability_levels,
        },
        "heldout_consistency": {
            "validation": valid_stats,
            "test": test_stats,
            "training_reference_events": {
                "levels": train_levels,
            },
        },
        "artifacts": {
            "cluster_npz": "results/research/rq3_hyperbolic/exp1_clusters.npz",
            "cluster_npz_sha256": __import__("hashlib").sha256(
                (OUT_DIR / "exp1_clusters.npz").read_bytes()
            ).hexdigest(),
            "distance_matrix_note": "exact JSD distance matrix is recomputable from the script; not stored in git",
        },
    }
    (OUT_DIR / "exp1_results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "out": str(OUT_DIR / "exp1_results.json"),
        "n_reference": n_main,
        "levels": [
            {k: row[k] for k in (
                "js_distance_threshold", "n_clusters", "mean_cluster_size_all",
                "mean_branching_all_parents", "mean_intra_similarity",
            )}
            for row in levels
        ],
        "user_half_stability": stability_levels,
        "heldout_valid_same_rates": valid_stats,
        "elapsed_s": time.time() - t0,
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
