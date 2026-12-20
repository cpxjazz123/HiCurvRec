"""Core utilities for prediction-relation geometry experiments (2018 dataset).

This module is intentionally CPU-only and independent of Stage2/Stage3 training.
Primary relation matrix: P(j | i) estimated from consecutive transitions in the
training sequences, with distance D_pred(i, j) = sqrt(JS(P_i, P_j)) (log base 2).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.cluster.hierarchy import cut_tree, fcluster, linkage
from scipy.sparse import csr_matrix, issparse
from scipy.spatial.distance import squareform
from scipy.stats import pearsonr, spearmanr

try:  # sklearn is present in genrec_env; keep import local to warn if missing.
    from sklearn.metrics import adjusted_rand_score
except Exception:  # pragma: no cover - only used when sklearn is unavailable.
    adjusted_rand_score = None


REPO_ROOT = Path(__file__).resolve().parents[3]
TRAIN_PATH = REPO_ROOT / "results" / "stage0_build_parquet_2018" / "train.parquet"
VALID_PATH = REPO_ROOT / "results" / "stage0_build_parquet_2018" / "valid.parquet"
TEST_PATH = REPO_ROOT / "results" / "stage0_build_parquet_2018" / "test.parquet"
N_ITEMS = 9922
SEED = 2026
MOTIF_NAMES = ("P4", "K1,3", "C4")


@dataclass(frozen=True)
class TrainingEvent:
    user: int
    history: tuple[int, ...]
    target: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_training_events(path: Path = TRAIN_PATH) -> list[TrainingEvent]:
    """Read one sequence per user from the last training row (canonical Stage2 view)."""
    frame = pd.read_parquet(path)
    last = frame.groupby("user", sort=False).tail(1)
    events: list[TrainingEvent] = []
    for user, history, target in zip(last["user"], last["history"], last["target"]):
        seq = tuple(int(x) for x in history)
        if not seq:
            raise ValueError(f"empty training history for user {user!r}")
        events.append(TrainingEvent(int(user), seq, int(target)))
    return events


def extract_transitions(
    events: Sequence[TrainingEvent],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return aligned (source, target, user) arrays for all train transitions."""
    src: list[int] = []
    dst: list[int] = []
    users: list[int] = []
    for event in events:
        sequence = event.history + (event.target,)
        for a, b in zip(sequence[:-1], sequence[1:]):
            src.append(a)
            dst.append(b)
            users.append(event.user)
    return (
        np.asarray(src, dtype=np.int64),
        np.asarray(dst, dtype=np.int64),
        np.asarray(users, dtype=np.int64),
    )


def count_transitions(
    src: np.ndarray, dst: np.ndarray
) -> tuple[Counter[tuple[int, int]], Counter[int], Counter[int]]:
    pair_counts: Counter[tuple[int, int]] = Counter()
    out_degree: Counter[int] = Counter()
    in_degree: Counter[int] = Counter()
    for a, b in zip(src.tolist(), dst.tolist()):
        pair_counts[(a, b)] += 1
        out_degree[a] += 1
        in_degree[b] += 1
    return pair_counts, out_degree, in_degree


def support_items(out_degree: Counter[int] | dict[int, int], minimum: int) -> np.ndarray:
    return np.asarray(
        sorted(int(item) for item, count in out_degree.items() if int(count) >= int(minimum)),
        dtype=np.int64,
    )


def load_heldout_events(path: Path) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_parquet(path)
    anchors = np.asarray([int(h[-1]) for h in frame["history"]], dtype=np.int64)
    targets = np.asarray(frame["target"], dtype=np.int64)
    return anchors, targets


def _sorted_probability_csr(
    items: np.ndarray,
    pair_counts: Counter[tuple[int, int]],
    vocab_size: int = N_ITEMS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    item_to_row = {int(item): row for row, item in enumerate(items)}
    per_item: dict[int, list[tuple[int, int]]] = {}
    for (a, b), count in pair_counts.items():
        row = item_to_row.get(int(a))
        if row is None:
            continue
        if not (0 <= int(b) < vocab_size):
            raise ValueError(f"target id {b} outside vocabulary")
        per_item.setdefault(row, []).append((int(b), int(count)))
    indptr = np.zeros(len(items) + 1, dtype=np.int64)
    indices: list[int] = []
    data: list[float] = []
    cursor = 0
    for row in range(len(items)):
        entries = sorted(per_item.get(row, []), key=lambda pair: pair[0])
        total = sum(count for _, count in entries)
        if total <= 0:
            raise ValueError(f"support item {items[row]} has zero out-degree")
        for b, count in entries:
            indices.append(b)
            data.append(count / total)
        cursor += len(entries)
        indptr[row + 1] = cursor
    return indptr, np.asarray(indices, dtype=np.int64), np.asarray(data, dtype=np.float64)


@njit(parallel=True, fastmath=True)
def _jsd_csr_kernel(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    n: int,
) -> np.ndarray:
    D = np.zeros((n, n), dtype=np.float32)
    for i in prange(n):
        si = indptr[i]
        ei = indptr[i + 1]
        for j in range(i + 1, n):
            sj = indptr[j]
            ej = indptr[j + 1]
            pi = si
            pj = sj
            jsd = 0.0
            while pi < ei and pj < ej:
                ci = indices[pi]
                cj = indices[pj]
                if ci == cj:
                    p = data[pi]
                    q = data[pj]
                    m = 0.5 * (p + q)
                    jsd += 0.5 * (p * math.log2(p / m) + q * math.log2(q / m))
                    pi += 1
                    pj += 1
                elif ci < cj:
                    jsd += 0.5 * data[pi]
                    pi += 1
                else:
                    jsd += 0.5 * data[pj]
                    pj += 1
            while pi < ei:
                jsd += 0.5 * data[pi]
                pi += 1
            while pj < ej:
                jsd += 0.5 * data[pj]
                pj += 1
            d = math.sqrt(max(jsd, 0.0))
            D[i, j] = d
            D[j, i] = d
    return D


def jsd_distance_matrix(
    items: np.ndarray,
    pair_counts: Counter[tuple[int, int]],
    vocab_size: int = N_ITEMS,
) -> np.ndarray:
    indptr, indices, data = _sorted_probability_csr(items, pair_counts, vocab_size)
    return _jsd_csr_kernel(indptr, indices, data, len(items))


@njit(parallel=True, fastmath=True)
def _jsd_dense_kernel(P: np.ndarray) -> np.ndarray:
    n = P.shape[0]
    n_cols = P.shape[1]
    D = np.zeros((n, n), dtype=np.float32)
    for i in prange(n):
        for j in range(i + 1, n):
            jsd = 0.0
            for k in range(n_cols):
                p = P[i, k]
                q = P[j, k]
                if p > 0.0 and q > 0.0:
                    m = 0.5 * (p + q)
                    jsd += 0.5 * (p * math.log2(p / m) + q * math.log2(q / m))
                elif p > 0.0:
                    jsd += 0.5 * p
                elif q > 0.0:
                    jsd += 0.5 * q
            D[i, j] = D[j, i] = math.sqrt(max(jsd, 0.0))
    return D


def smoothed_probability_matrix(
    items: np.ndarray,
    pair_counts: Counter[tuple[int, int]],
    global_marginal: np.ndarray,
    mu: float,
    vocab_size: int = N_ITEMS,
) -> np.ndarray:
    """Dirichlet shrinkage P_i^(mu) = (counts_i + mu*q) / (n_i + mu)."""
    item_to_row = {int(item): row for row, item in enumerate(items)}
    counts = np.zeros((len(items), vocab_size), dtype=np.float64)
    out = np.zeros(len(items), dtype=np.float64)
    for (a, b), count in pair_counts.items():
        row = item_to_row.get(int(a))
        if row is not None:
            counts[row, int(b)] += float(count)
            out[row] += float(count)
    if mu < 0:
        raise ValueError("mu must be non-negative")
    if mu == 0:
        if np.any(out <= 0):
            raise ValueError("zero out-degree support item")
        return counts / out[:, None]
    return (counts + float(mu) * global_marginal[None, :]) / (out[:, None] + float(mu))


def jsd_distance_matrix_from_dense(P: np.ndarray) -> np.ndarray:
    return _jsd_dense_kernel(np.ascontiguousarray(P, dtype=np.float64))


def distance_quantiles(D: np.ndarray, quantiles: Iterable[float] | None = None) -> dict[str, float]:
    n = D.shape[0]
    values = D[np.triu_indices(n, 1)].astype(np.float64)
    if quantiles is None:
        quantiles = (0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0)
    out: dict[str, float] = {}
    for q in quantiles:
        out[f"q{int(round(float(q) * 100)):02d}"] = float(np.quantile(values, float(q)))
    out["mean"] = float(values.mean())
    out["median"] = float(np.median(values))
    out["diameter"] = float(values.max())
    out["fraction_at_one"] = float(np.mean(values >= 1.0 - 1e-7))
    out["unique_values_rounded_4"] = int(len(np.unique(np.round(values, 4))))
    return out


def _quad_delta(D: np.ndarray, quad: Sequence[int]) -> float:
    a, b, c, d = (int(x) for x in quad)
    sums = sorted(
        (
            float(D[a, b] + D[c, d]),
            float(D[a, c] + D[b, d]),
            float(D[a, d] + D[b, c]),
        )
    )
    return 0.5 * (sums[2] - sums[1])


def gromov_delta_stats(
    D: np.ndarray,
    *,
    samples: int = 200_000,
    top_k: int = 10,
    seed: int = SEED,
    refine: bool = True,
) -> dict[str, float]:
    """Estimate 4-point Gromov delta by random quadruples + coordinate ascent.

    For a quadruple, delta4 = 0.5 * (largest - middle) of the three opposite-pair
    sums. Refinement maximizes delta4 over each coordinate starting from the
    top random quadruples, giving a closer estimate of worst-case delta.
    """
    n = D.shape[0]
    if n < 4:
        return {
            "random_max": 0.0,
            "random_p99": 0.0,
            "random_median": 0.0,
            "refined_max": 0.0,
            "diameter": float(D.max()) if n else 0.0,
            "refined_rel_max": 0.0,
        }
    rng = np.random.default_rng(int(seed))
    q = rng.integers(0, n, size=(int(samples), 4), dtype=np.int64)
    mask = np.ones(len(q), dtype=bool)
    for i in range(4):
        for j in range(i + 1, 4):
            mask &= q[:, i] != q[:, j]
    q = q[mask]
    if len(q) == 0:
        raise ValueError("no distinct quadruples sampled")
    s1 = D[q[:, 0], q[:, 1]].astype(np.float64) + D[q[:, 2], q[:, 3]].astype(np.float64)
    s2 = D[q[:, 0], q[:, 2]].astype(np.float64) + D[q[:, 1], q[:, 3]].astype(np.float64)
    s3 = D[q[:, 0], q[:, 3]].astype(np.float64) + D[q[:, 1], q[:, 2]].astype(np.float64)
    sums = np.sort(np.stack([s1, s2, s3], axis=1), axis=1)
    deltas = 0.5 * (sums[:, 2] - sums[:, 1])
    random_max = float(deltas.max())
    random_p99 = float(np.quantile(deltas, 0.99))
    random_median = float(np.median(deltas))
    refined_max = random_max
    if refine:
        take = min(int(top_k), len(deltas))
        candidate_idx = np.argpartition(deltas, -take)[-take:]
        seen: set[tuple[int, ...]] = set()
        for index in candidate_idx:
            start = tuple(int(x) for x in q[index])
            if start in seen:
                continue
            seen.add(start)
            quad = list(start)
            current = _quad_delta(D, quad)
            for _ in range(6):
                changed = False
                for pos in range(4):
                    others = [quad[j] for j in range(4) if j != pos]
                    a, b, c = others
                    x1 = D[:, a].astype(np.float64) + float(D[b, c])
                    x2 = D[:, b].astype(np.float64) + float(D[a, c])
                    x3 = D[:, c].astype(np.float64) + float(D[a, b])
                    trial_sums = np.sort(np.stack([x1, x2, x3], axis=1), axis=1)
                    trial_deltas = 0.5 * (trial_sums[:, 2] - trial_sums[:, 1])
                    for other in others:
                        trial_deltas[other] = -1.0
                    best = int(np.argmax(trial_deltas))
                    value = float(trial_deltas[best])
                    if value > current + 1e-12:
                        quad[pos] = best
                        current = value
                        changed = True
                if not changed:
                    break
            if current > refined_max:
                refined_max = current
    diameter = float(D.max())
    return {
        "random_max": random_max,
        "random_p99": random_p99,
        "random_median": random_median,
        "refined_max": float(refined_max),
        "diameter": diameter,
        "refined_rel_max": float(refined_max / diameter) if diameter > 0 else 0.0,
        "random_max_rel": float(random_max / diameter) if diameter > 0 else 0.0,
    }


def null_shuffled_counts(
    src: np.ndarray,
    dst: np.ndarray,
    seed: int,
) -> Counter[tuple[int, int]]:
    """Degree-preserving target shuffle: permute dst across transitions.

    Preserves every source item's out-degree and the global target frequency
    while removing source-specific next-item distributions.
    """
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(len(dst))
    shuffled_dst = dst[perm]
    return Counter(zip(src.tolist(), shuffled_dst.tolist()))


def neighborhood_growth(D: np.ndarray, radii: Sequence[float]) -> list[dict[str, float]]:
    n = D.shape[0]
    records: list[dict[str, float]] = []
    for radius in radii:
        counts = (D <= float(radius)).sum(axis=1).astype(np.float64) - 1.0
        records.append(
            {
                "radius": float(radius),
                "mean_neighbors": float(counts.mean()),
                "median_neighbors": float(np.median(counts)),
                "fraction_population": float(counts.mean() / max(n - 1, 1)),
            }
        )
    return records


def linkage_from_distance(D: np.ndarray) -> np.ndarray:
    symmetric = 0.5 * (D + D.T)
    np.fill_diagonal(symmetric, 0.0)
    condensed = squareform(np.maximum(symmetric, 0.0), checks=False)
    return linkage(condensed, method="average")


def cluster_summary(Z: np.ndarray, thresholds: Sequence[float]) -> list[dict[str, float]]:
    m = Z.shape[0] + 1
    records: list[dict[str, float]] = []
    for threshold in thresholds:
        labels = fcluster(Z, t=float(threshold), criterion="distance")
        _, counts = np.unique(labels, return_counts=True)
        records.append(
            {
                "threshold": float(threshold),
                "n_clusters": int(len(counts)),
                "n_nontrivial": int((counts >= 2).sum()),
                "n_singletons": int((counts == 1).sum()),
                "largest_fraction": float(counts.max() / m) if len(counts) else 0.0,
            }
        )
    return records


def partition_at_k(Z: np.ndarray, k: int) -> np.ndarray:
    m = Z.shape[0] + 1
    k = max(1, min(int(k), m))
    labels = cut_tree(Z, n_clusters=k).ravel()
    return np.asarray(labels, dtype=np.int64)


def ari_between(a: np.ndarray, b: np.ndarray) -> float:
    if adjusted_rand_score is None:
        raise RuntimeError("sklearn is required for adjusted_rand_score")
    return float(adjusted_rand_score(a, b))


def split_half_distances(
    items: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    users: np.ndarray,
    *,
    min_half_degree: int = 5,
    seed: int = SEED,
    include_partitions: bool = True,
    include_null: bool = True,
    null_replicates: int = 3,
) -> dict[str, object]:
    """User-level split-half stability of D_pred, with randomized-target null."""
    unique_users = np.unique(users)
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(unique_users)
    half = len(order) // 2
    user_set_a = set(int(x) for x in order[:half])
    member_a = np.asarray([int(u) in user_set_a for u in users], dtype=bool)
    member_b = ~member_a

    def _half_counts(mask: np.ndarray) -> Counter[tuple[int, int]]:
        return Counter(
            zip(src[mask].tolist(), dst[mask].tolist())
        )

    pair_a = _half_counts(member_a)
    pair_b = _half_counts(member_b)
    out_a: Counter[int] = Counter()
    out_b: Counter[int] = Counter()
    for (a, _), count in pair_a.items():
        out_a[a] += count
    for (a, _), count in pair_b.items():
        out_b[a] += count
    common = np.asarray(
        sorted(
            int(item)
            for item in items
            if out_a.get(int(item), 0) >= min_half_degree
            and out_b.get(int(item), 0) >= min_half_degree
        ),
        dtype=np.int64,
    )
    if len(common) < 4:
        return {
            "n_common_items": int(len(common)),
            "error": "fewer than 4 common items",
        }
    D_a = jsd_distance_matrix(common, pair_a)
    D_b = jsd_distance_matrix(common, pair_b)
    upper = np.triu_indices(len(common), 1)
    va = D_a[upper].astype(np.float64)
    vb = D_b[upper].astype(np.float64)
    result: dict[str, object] = {
        "n_common_items": int(len(common)),
        "pearson": float(pearsonr(va, vb)[0]),
        "spearman": float(spearmanr(va, vb)[0]),
    }
    k_levels = [k for k in (5, 10, 20, 50, 100) if k <= len(common)]
    if include_partitions:
        Z_a = linkage_from_distance(D_a)
        Z_b = linkage_from_distance(D_b)
        result["ari_by_k"] = {
            str(k): ari_between(partition_at_k(Z_a, k), partition_at_k(Z_b, k))
            for k in k_levels
        }

    if include_null:
        # Null baseline: independently shuffle targets within each half, keeping
        # the same user membership, source out-degrees and target marginals.
        null_results = []
        for rep in range(int(null_replicates)):
            src_a, dst_a = src[member_a], dst[member_a]
            src_b, dst_b = src[member_b], dst[member_b]
            null_a = null_shuffled_counts(src_a, dst_a, seed + 100 + rep)
            null_b = null_shuffled_counts(src_b, dst_b, seed + 200 + rep)
            nD_a = jsd_distance_matrix(common, null_a)
            nD_b = jsd_distance_matrix(common, null_b)
            nva = nD_a[upper].astype(np.float64)
            nvb = nD_b[upper].astype(np.float64)
            record: dict[str, object] = {
                "pearson": float(pearsonr(nva, nvb)[0]),
                "spearman": float(spearmanr(nva, nvb)[0]),
            }
            if include_partitions:
                nZ_a = linkage_from_distance(nD_a)
                nZ_b = linkage_from_distance(nD_b)
                record["ari_by_k"] = {
                    str(k): ari_between(
                        partition_at_k(nZ_a, k), partition_at_k(nZ_b, k)
                    )
                    for k in k_levels
                }
            null_results.append(record)
        result["null_pearson_mean"] = float(
            np.mean([r["pearson"] for r in null_results])
        )
        result["null_pearson_std"] = float(
            np.std([r["pearson"] for r in null_results])
        )
        result["null_spearman_mean"] = float(
            np.mean([r["spearman"] for r in null_results])
        )
        result["null_spearman_std"] = float(
            np.std([r["spearman"] for r in null_results])
        )
        result["null_replicates"] = int(null_replicates)
        if include_partitions:
            ari_keys = list(k_levels)
            result["null_ari_by_k_mean"] = {
                str(k): float(
                    np.mean([r["ari_by_k"][str(k)] for r in null_results])
                )
                for k in ari_keys
            }
            result["null_ari_by_k_std"] = {
                str(k): float(
                    np.std([r["ari_by_k"][str(k)] for r in null_results])
                )
                for k in ari_keys
            }
    return result


def heldout_pair_separation(
    D: np.ndarray,
    items: np.ndarray,
    anchors: np.ndarray,
    targets: np.ndarray,
    *,
    threshold_for_density: float = 0.95,
    bootstrap_samples: int = 1000,
    seed: int = SEED,
) -> dict[str, object]:
    """Compare held-out (anchor, target) pairs with alternative targets in S."""
    n = len(items)
    index = {int(item): row for row, item in enumerate(items)}
    unique_pairs: set[tuple[int, int]] = set()
    n_events = 0
    for anchor, target in zip(anchors.tolist(), targets.tolist()):
        i = index.get(int(anchor))
        j = index.get(int(target))
        if i is None or j is None or i == j:
            continue
        n_events += 1
        unique_pairs.add((i, j))
    if not unique_pairs:
        return {
            "n_events": 0,
            "n_unique_pairs": 0,
            "error": "no held-out pair inside support",
        }
    pairs = np.asarray(sorted(unique_pairs), dtype=np.int64)
    pair_d = D[pairs[:, 0], pairs[:, 1]].astype(np.float64)
    row_sums = D.astype(np.float64).sum(axis=1)
    other_mean = (row_sums[pairs[:, 0]] - pair_d) / max(n - 2, 1)
    diffs = other_mean - pair_d
    all_values = D[np.triu_indices(n, 1)].astype(np.float64)
    sorted_all = np.sort(all_values)
    percentiles = np.searchsorted(sorted_all, pair_d, side="right") / max(len(sorted_all), 1)
    rng = np.random.default_rng(int(seed))
    boot_means = np.empty(int(bootstrap_samples), dtype=np.float64)
    for b in range(int(bootstrap_samples)):
        idx = rng.integers(0, len(diffs), size=len(diffs))
        boot_means[b] = float(diffs[idx].mean())
    return {
        "n_events": int(n_events),
        "n_unique_pairs": int(len(pairs)),
        "mean_pair_distance": float(pair_d.mean()),
        "median_pair_distance": float(np.median(pair_d)),
        "mean_all_pair_distance": float(all_values.mean()),
        "median_all_pair_distance": float(np.median(all_values)),
        "fraction_pair_below_threshold": float(np.mean(pair_d < threshold_for_density)),
        "fraction_all_below_threshold": float(np.mean(all_values < threshold_for_density)),
        "mean_anchor_other_minus_pair": float(diffs.mean()),
        "bootstrap_ci95": [
            float(np.quantile(boot_means, 0.025)),
            float(np.quantile(boot_means, 0.975)),
        ],
        "mean_pair_distance_percentile": float(percentiles.mean()),
    }


def build_prefix_graph(events: Sequence[TrainingEvent], n_items: int = N_ITEMS) -> csr_matrix:
    """Binary undirected behavior prefix graph from history pairs (no last->target)."""
    left: list[int] = []
    right: list[int] = []
    for event in events:
        sequence = event.history
        for a, b in zip(sequence[:-1], sequence[1:]):
            if int(a) != int(b):
                left.append(int(a))
                right.append(int(b))
                left.append(int(b))
                right.append(int(a))
    graph = csr_matrix(
        (np.ones(len(left), dtype=np.int8), (left, right)), shape=(n_items, n_items)
    )
    graph.sum_duplicates()
    graph.data[:] = 1
    graph.eliminate_zeros()
    return graph


def _as_binary_csr(adjacency) -> csr_matrix:
    matrix = adjacency if issparse(adjacency) else csr_matrix(np.asarray(adjacency))
    matrix = matrix.tocsr()
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("adjacency must be square")
    if (matrix - matrix.T).nnz != 0:
        raise ValueError("adjacency must be symmetric")
    data = np.asarray(matrix.data)
    if data.size and not np.all((data == 0) | (data == 1)):
        raise ValueError("adjacency must be binary")
    matrix = matrix.astype(np.int8)
    if matrix.diagonal().any():
        raise ValueError("adjacency must have no self loops")
    matrix.eliminate_zeros()
    return matrix.tocsr()


def motif_edge_weights(adjacency) -> dict[str, csr_matrix]:
    """Count induced 4-node motifs containing each undirected edge.

    Matches the MotifGraphSID definition: P4, K1,3 and chordless C4 counts.
    """
    binary = _as_binary_csr(adjacency)
    n = binary.shape[0]
    indptr = binary.indptr
    indices = binary.indices
    neighbours = [set(int(x) for x in indices[indptr[i] : indptr[i + 1]]) for i in range(n)]
    rows: dict[str, list[int]] = {name: [] for name in MOTIF_NAMES}
    cols: dict[str, list[int]] = {name: [] for name in MOTIF_NAMES}
    values: dict[str, list[int]] = {name: [] for name in MOTIF_NAMES}
    for u in range(n):
        nu = neighbours[u]
        for v in sorted(nu):
            if v <= u:
                continue
            nv = neighbours[v]
            xset = nu - nv - {v}
            yset = nv - nu - {u}
            edges_xy = sum(len(neighbours[x] & yset) for x in xset)
            edges_x = sum(len(neighbours[x] & xset) for x in xset) // 2
            edges_y = sum(len(neighbours[y] & yset) for y in yset) // 2
            k13 = (
                len(xset) * (len(xset) - 1) // 2
                - edges_x
                + len(yset) * (len(yset) - 1) // 2
                - edges_y
            )
            c4 = edges_xy
            p4_middle = len(xset) * len(yset) - edges_xy
            forbidden = nu | nv | {u, v}
            p4_end = sum(len(neighbours[x] - forbidden) for x in xset)
            p4_end += sum(len(neighbours[y] - forbidden) for y in yset)
            counts = {"P4": p4_middle + p4_end, "K1,3": k13, "C4": c4}
            for name, count in counts.items():
                if count:
                    rows[name].append(u)
                    cols[name].append(v)
                    rows[name].append(v)
                    cols[name].append(u)
                    values[name].append(count)
                    values[name].append(count)
    output: dict[str, csr_matrix] = {}
    for name in MOTIF_NAMES:
        if rows[name]:
            data = np.asarray(values[name], dtype=np.float64)
            output[name] = csr_matrix((data, (rows[name], cols[name])), shape=(n, n))
        else:
            output[name] = csr_matrix((n, n), dtype=np.float64)
        output[name].eliminate_zeros()
    return output
