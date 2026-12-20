#!/usr/bin/env python3
"""New RQ2 experiment: unsupervised purchase-relation clustering and motif preference.

No LLM and no model training are used.  Eight relation features are computed
from training metadata/behaviour resources, standardized, and clustered with
K-Means on training transition pairs.  The learned cluster centres assign the
24,772 held-out test pairs (last test history item -> true next item) to
discovered purchase-relation types, then existing RQ2 per-sample Top-10 hit
arrays are evaluated within each cluster.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chisquare
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

REPO = _REPO_ROOT
OUT_DIR = REPO / "results/research/rq2_relation_preference"
LOGS_DIR = OUT_DIR / "logs"
TRAIN_PATH = REPO / "results/stage0_build_parquet_2018/train.parquet"
TEST_PATH = REPO / "results/stage0_build_parquet_2018/test.parquet"
EMBEDDING_PATH = (
    REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy"
)
ATTRIBUTES_PATH = (
    REPO / "dataset/Amazon_2018_Instruments/metadata.attributes.jsonl"
)
RAW_META_PATH = (
    REPO / "dataset/Amazon_2018_Instruments/meta_Musical_Instruments.json.gz"
)
PER_SAMPLE_DIR = (
    REPO / "results/research/rq2_full_pipeline/per_sample"
)

FEATURE_NAMES = (
    "semantic_cosine",
    "category_distance",
    "brand_same",
    "price_log_ratio",
    "copurchase_lift",
    "neighbor_jaccard",
    "next_dist_similarity",
    "transition_directionality",
)
MODEL_ORDER = (
    "full_graph",
    "p4",
    "k13",
    "c4",
    "uniform_fusion",
    "task_fusion",
)
MODEL_LABELS = {
    "full_graph": "完整共购图",
    "p4": "四节点链 P4",
    "k13": "三叶星形 K1,3",
    "c4": "无弦四环 C4",
    "uniform_fusion": "均匀融合",
    "task_fusion": "任务导向融合",
}
SINGLE_MODELS = ("p4", "k13", "c4")
K_RANGE = tuple(range(2, 9))
K_SELECTION_STABILITY_MIN = 0.80
SILHOUETTE_SAMPLE = 6000
STABILITY_SEEDS = (43, 44, 45)
KMEANS_SEED = 42
N_INIT = 10
PERMUTATION_SAMPLES = 2000
PERMUTATION_SEED = 42
CONTROL_PAIRS = (
    ("p4", "k13"),
    ("p4", "c4"),
    ("k13", "c4"),
    ("task_fusion", "p4"),
    ("task_fusion", "k13"),
    ("task_fusion", "c4"),
    ("task_fusion", "uniform_fusion"),
)
ALL_MODEL_PAIRS = tuple(
    (MODEL_ORDER[i], MODEL_ORDER[j])
    for i in range(len(MODEL_ORDER))
    for j in range(i + 1, len(MODEL_ORDER))
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def category_path_distance(cat_a, cat_b):
    """Normalized hierarchical path distance; None if either category is missing."""
    if not cat_a or not cat_b:
        return None
    a, b = list(cat_a), list(cat_b)
    lcp = 0
    for x, y in zip(a, b):
        if x != y:
            break
        lcp += 1
    denom = len(a) + len(b)
    if denom == 0:
        return None
    return float((len(a) + len(b) - 2 * lcp) / denom)


def price_abs_log_ratio(price_a, price_b):
    """Absolute log price ratio |log(price_A / price_B)|; None if missing."""
    if price_a is None or price_b is None:
        return None
    if not (price_a > 0.0 and price_b > 0.0):
        return None
    return float(abs(math.log(float(price_a) / float(price_b))))


def copurchase_lift(cooc_count, n_users, count_a, count_b):
    if not cooc_count or not n_users or not count_a or not count_b:
        return 0.0
    return float(cooc_count * n_users / (count_a * count_b))


def neighbor_jaccard(item_a, item_b, neighbors):
    set_a = neighbors.get(int(item_a), set())
    set_b = neighbors.get(int(item_b), set())
    if not set_a or not set_b:
        return 0.0
    union = len(set_a | set_b)
    if not union:
        return 0.0
    return float(len(set_a & set_b) / union)


def transition_directionality(transition_counts, source_counts, item_a, item_b):
    a, b = int(item_a), int(item_b)
    if a == b:
        return 0.0
    count_ab = transition_counts.get((a, b), 0)
    count_ba = transition_counts.get((b, a), 0)
    source_a = source_counts.get(a, 0)
    source_b = source_counts.get(b, 0)
    prob_ab = count_ab / source_a if source_a else 0.0
    prob_ba = count_ba / source_b if source_b else 0.0
    return float(abs(prob_ab - prob_ba))


def next_dist_similarity(dist_a, dist_b):
    """1 - sqrt(JSD with base-2 logs) between sparse probability dicts."""
    if not dist_a or not dist_b:
        return None
    ln2 = math.log(2.0)
    js = 0.0
    for key, p in dist_a.items():
        q = dist_b.get(key, 0.0)
        if p <= 0.0 and q <= 0.0:
            continue
        m = 0.5 * (p + q)
        if p > 0.0:
            js += 0.5 * p * math.log(p / m)
        if q > 0.0:
            js += 0.5 * q * math.log(q / m)
    for key, q in dist_b.items():
        if key in dist_a:
            continue
        if q <= 0.0:
            continue
        m = 0.5 * q
        js += 0.5 * q * math.log(q / m)
    js = max(0.0, js / ln2)
    return float(1.0 - math.sqrt(min(max(js, 0.0), 1.0)))


def load_item_metadata():
    attrs = {}
    with ATTRIBUTES_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            item_id = int(row["item"].split(":")[1])
            attrs[item_id] = row
    brand = {}
    category = {}
    asins = set()
    for item_id, row in attrs.items():
        brand_raw = row.get("brand")
        brand[item_id] = (
            str(brand_raw).strip().casefold() if brand_raw else None
        )
        cat = row.get("category")
        category[item_id] = (
            [str(x).strip() for x in cat] if cat else None
        )
        asin = row.get("asin")
        if asin:
            asins.add(str(asin).strip())
    price_by_asin = {}
    price_pattern = re.compile(r"^\s*\$?\s*([0-9]+(?:\.[0-9]+)?)")
    with gzip.open(RAW_META_PATH, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            asin = str(row.get("asin", "")).strip()
            if asin not in asins:
                continue
            price_text = row.get("price") or ""
            match = price_pattern.match(str(price_text))
            if match:
                price_value = float(match.group(1))
                if price_value > 0.0:
                    price_by_asin[asin] = price_value
    price = {}
    for item_id, row in attrs.items():
        asin = str(row.get("asin") or "").strip()
        price[item_id] = price_by_asin.get(asin)
    return {
        "brand": brand,
        "category": category,
        "price": price,
        "n_items": len(attrs),
        "brand_items": int(sum(v is not None for v in brand.values())),
        "category_items": int(sum(v is not None for v in category.values())),
        "price_items": int(sum(v is not None for v in price.values())),
        "asin_items": int(sum(bool(row.get("asin")) for row in attrs.values())),
    }


def _load_transition_resources(train_pairs, n_items: int):
    source_counts = Counter()
    target_counts = Counter()
    transition_counts = Counter()
    row_counts = defaultdict(Counter)
    for a, b in train_pairs:
        if a == b:
            continue
        source_counts[a] += 1
        target_counts[b] += 1
        transition_counts[(a, b)] += 1
        row_counts[a][b] += 1
    out_dist = [None] * n_items
    for source, counts in row_counts.items():
        total = float(sum(counts.values()))
        out_dist[int(source)] = {
            int(target): float(count / total)
            for target, count in counts.items()
        }
    for item in range(n_items):
        if out_dist[item] is None:
            out_dist[item] = {}
    return {
        "source_counts": source_counts,
        "target_counts": target_counts,
        "transition_counts": transition_counts,
        "out_dist": out_dist,
    }


def _load_basket_resources(train_frame, n_items: int):
    last = train_frame.groupby("user", sort=False).tail(1)
    item_user_counts = Counter()
    pair_cooc = Counter()
    neighbors = defaultdict(set)
    n_users = 0
    for history, target in zip(last["history"], last["target"]):
        sequence = []
        seen = set()
        for item in list(history) + [target]:
            item = int(item)
            if item not in seen:
                seen.add(item)
                sequence.append(item)
        if len(sequence) < 2:
            continue
        n_users += 1
        for item in sequence:
            item_user_counts[item] += 1
        for i in range(len(sequence)):
            for j in range(i + 1, len(sequence)):
                a, b = sequence[i], sequence[j]
                if a > b:
                    a, b = b, a
                pair_cooc[(a, b)] += 1
                neighbors[a].add(b)
                neighbors[b].add(a)
    return {
        "item_user_counts": item_user_counts,
        "pair_cooc": pair_cooc,
        "neighbors": neighbors,
        "n_users": n_users,
    }


def load_data_and_resources():
    train_frame = pd.read_parquet(TRAIN_PATH)
    test_frame = pd.read_parquet(TEST_PATH)
    train_pairs = [
        (int(h[-1]), int(t))
        for h, t in zip(train_frame["history"], train_frame["target"])
    ]
    test_anchors = []
    test_targets = []
    test_history_lengths = []
    test_anchors_raw = []
    for history, target in zip(
        test_frame["history"], test_frame["target"]
    ):
        items = [int(x) for x in history]
        test_anchors_raw.append(items[-1] if items else -1)
        test_history_lengths.append(len(items))
        test_anchors.append(items[-1] if items else -1)
        test_targets.append(int(target))
    test_pairs = list(zip(test_anchors, test_targets))
    test_history_lengths = np.asarray(test_history_lengths, dtype=np.int64)
    embeddings = np.load(EMBEDDING_PATH, allow_pickle=False).astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    embeddings_unit = embeddings / norms
    metadata = load_item_metadata()
    transitions = _load_transition_resources(train_pairs, len(embeddings))
    baskets = _load_basket_resources(train_frame, len(embeddings))
    resources = {
        "embeddings_unit": embeddings_unit,
        "metadata": metadata,
        "transitions": transitions,
        "baskets": baskets,
        "js_cache": {},
    }
    return {
        "train_pairs": np.asarray(train_pairs, dtype=np.int64),
        "test_pairs": np.asarray(test_pairs, dtype=np.int64),
        "test_history_lengths": test_history_lengths,
        "resources": resources,
    }


def build_pair_feature_matrix(
    pairs: np.ndarray,
    resources: dict,
    *,
    medians: dict | None = None,
):
    """Compute raw 8 features; missing metadata/next-dist cells are NaN."""
    pairs = np.asarray(pairs, dtype=np.int64)
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("pairs must have shape [N, 2]")
    source = pairs[:, 0]
    target = pairs[:, 1]
    n = pairs.shape[0]
    out = np.full((n, len(FEATURE_NAMES)), np.nan, dtype=np.float64)

    emb = resources["embeddings_unit"]
    out[:, 0] = np.einsum("ij,ij->i", emb[source], emb[target])

    meta = resources["metadata"]
    brand = meta["brand"]
    category = meta["category"]
    price = meta["price"]
    for idx in range(n):
        a, b = int(source[idx]), int(target[idx])
        cat_value = category.get(a)
        cat_other = category.get(b)
        if cat_value and cat_other:
            out[idx, 1] = category_path_distance(cat_value, cat_other)
        brand_a = brand.get(a)
        brand_b = brand.get(b)
        if brand_a is not None and brand_b is not None:
            out[idx, 2] = 1.0 if brand_a == brand_b else 0.0
        price_a, price_b = price.get(a), price.get(b)
        if price_a is not None and price_b is not None:
            value = price_abs_log_ratio(price_a, price_b)
            if value is not None:
                out[idx, 3] = value

    baskets = resources["baskets"]
    item_users = baskets["item_user_counts"]
    pair_cooc = baskets["pair_cooc"]
    neighbors = baskets["neighbors"]
    n_users = baskets["n_users"]
    for idx in range(n):
        a, b = int(source[idx]), int(target[idx])
        if a == b:
            out[idx, 4] = 0.0
            out[idx, 5] = 0.0
            continue
        key = (a, b) if a <= b else (b, a)
        out[idx, 4] = copurchase_lift(
            pair_cooc.get(key, 0),
            n_users,
            item_users.get(a, 0),
            item_users.get(b, 0),
        )
        out[idx, 5] = neighbor_jaccard(a, b, neighbors)

    transitions = resources["transitions"]
    out_dist = transitions["out_dist"]
    transition_counts = transitions["transition_counts"]
    source_counts = transitions["source_counts"]
    js_cache = resources["js_cache"]
    for idx in range(n):
        a, b = int(source[idx]), int(target[idx])
        key = (a, b) if a <= b else (b, a)
        if key in js_cache:
            sim = js_cache[key]
        else:
            sim = next_dist_similarity(out_dist[a], out_dist[b])
            js_cache[key] = sim
        if sim is not None:
            out[idx, 6] = sim
        out[idx, 7] = transition_directionality(
            transition_counts, source_counts, a, b
        )
    return out


def impute_features(
    train_features: np.ndarray,
    test_features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
    train = np.asarray(train_features, dtype=np.float64)
    test = np.asarray(test_features, dtype=np.float64)
    medians = {}
    train_missing = {}
    test_missing = {}
    train_imp = train.copy()
    test_imp = test.copy()
    for col, name in enumerate(FEATURE_NAMES):
        tr_nan = np.isnan(train[:, col])
        te_nan = np.isnan(test[:, col])
        train_missing[name] = float(tr_nan.mean())
        test_missing[name] = float(te_nan.mean())
        if tr_nan.any():
            median = float(np.nanmedian(train[:, col]))
            medians[name] = median
            train_imp[tr_nan, col] = median
            test_imp[te_nan, col] = median
        else:
            medians[name] = None
        # Any remaining NaN in test (if train had no NaN) falls back to 0 median.
        if np.isnan(test_imp[:, col]).any():
            fallback = (
                float(medians[name])
                if medians[name] is not None
                else float(np.nanmedian(train[:, col]))
            )
            test_imp[np.isnan(test_imp[:, col]), col] = fallback
    return train_imp, test_imp, {
        "medians": medians,
        "missing_rate_train": train_missing,
        "missing_rate_test": test_missing,
    }


def select_kmeans_k(train_scaled: np.ndarray) -> dict:
    n = train_scaled.shape[0]
    sample_size = min(SILHOUETTE_SAMPLE, n)
    rng = np.random.default_rng(KMEANS_SEED)
    sample_indices = np.sort(
        rng.choice(n, size=sample_size, replace=False)
    )
    rows = []
    for k in K_RANGE:
        t0 = time.time()
        model = KMeans(
            n_clusters=k,
            n_init=N_INIT,
            max_iter=300,
            tol=1e-4,
            random_state=KMEANS_SEED,
            algorithm="lloyd",
        ).fit(train_scaled)
        labels = model.labels_
        silhouette = float(
            silhouette_score(
                train_scaled[sample_indices],
                labels[sample_indices],
                metric="euclidean",
            )
        )
        ari_values = []
        for seed in STABILITY_SEEDS:
            alt = KMeans(
                n_clusters=k,
                n_init=N_INIT,
                max_iter=300,
                tol=1e-4,
                random_state=seed,
                algorithm="lloyd",
            ).fit(train_scaled)
            ari_values.append(
                float(adjusted_rand_score(labels, alt.labels_))
            )
        stability = float(np.mean(ari_values))
        row = {
            "k": int(k),
            "silhouette": silhouette,
            "stability_ari_mean": stability,
            "stability_ari_seeds": {
                str(seed): value
                for seed, value in zip(STABILITY_SEEDS, ari_values)
            },
            "inertia": float(model.inertia_),
            "fit_seconds": float(time.time() - t0),
        }
        rows.append(row)
        print(
            f"[rq2rel] k={k} silhouette={silhouette:.5f} "
            f"stability_ari={stability:.5f} "
            f"inertia={model.inertia_:.3f} ({time.time()-t0:.1f}s)",
            flush=True,
        )
    eligible = [
        row for row in rows
        if row["stability_ari_mean"] >= K_SELECTION_STABILITY_MIN
    ]
    pool = eligible if eligible else rows
    selected = max(
        pool,
        key=lambda row: (
            row["silhouette"],
            row["stability_ari_mean"],
            -row["k"],
        ),
    )
    return {
        "k_values": rows,
        "stability_threshold": K_SELECTION_STABILITY_MIN,
        "eligible_ks": [row["k"] for row in eligible],
        "selected_k": int(selected["k"]),
        "selected_silhouette": float(selected["silhouette"]),
        "selected_stability_ari": float(selected["stability_ari_mean"]),
        "selection_rule": (
            "max silhouette among k with mean ARI >= 0.80; if none qualifies "
            "max silhouette overall"
        ),
    }


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict:
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    a_only = int(np.sum(a & ~b))
    b_only = int(np.sum(~a & b))
    discordant = a_only + b_only
    p = 1.0 if discordant == 0 else float(
        binomtest(a_only, discordant, 0.5).pvalue
    )
    return {
        "a_hits": int(a.sum()),
        "b_hits": int(b.sum()),
        "a_only": a_only,
        "b_only": b_only,
        "discordant": discordant,
        "delta_pp": float(100.0 * (a.mean() - b.mean())),
        "mcnemar_exact_p": p,
    }


def stratified_paired_permutation_p(
    diff: np.ndarray,
    strata: np.ndarray,
    *,
    n_perm: int = PERMUTATION_SAMPLES,
    seed: int = PERMUTATION_SEED,
) -> float:
    """Independent sign-flip permutation test with equal-stratum weights."""
    diff = np.asarray(diff, dtype=np.int8)
    strata = np.asarray(strata)
    if diff.shape != strata.shape:
        raise ValueError("diff and strata must have identical shape")
    if diff.size == 0:
        return 1.0
    unique, inverse, counts = np.unique(
        strata, return_inverse=True, return_counts=True
    )
    n_strata = len(unique)
    weights = 1.0 / (counts[inverse].astype(np.float64) * n_strata)
    nonzero = diff != 0
    if not np.any(nonzero):
        return 1.0
    weighted_values = weights[nonzero] * diff[nonzero].astype(np.float64)
    observed = float(abs(weighted_values.sum()))
    rng = np.random.default_rng(int(seed))
    signs = (
        rng.integers(0, 2, size=(int(n_perm), weighted_values.size), dtype=np.int8) * 2
        - 1
    )
    perm_stats = np.abs(signs @ weighted_values)
    ge = int(np.count_nonzero(perm_stats >= observed - 1e-12))
    return float((1 + ge) / (int(n_perm) + 1))


def stratified_control_test(
    hits_a: np.ndarray,
    hits_b: np.ndarray,
    *,
    target_items: np.ndarray,
    pop_history_strata: np.ndarray,
) -> dict:
    hits_a = np.asarray(hits_a, dtype=bool)
    hits_b = np.asarray(hits_b, dtype=bool)
    if hits_a.shape != hits_b.shape:
        raise ValueError("hit arrays differ in shape")
    diff = hits_a.astype(np.int8) - hits_b.astype(np.int8)
    result = {
        "paired_mcnemar_exact": mcnemar_exact(hits_a, hits_b),
    }
    for name, strata in (
        ("target_item", target_items),
        ("popularity_history_length", pop_history_strata),
    ):
        strata = np.asarray(strata)
        unique, inverse, counts = np.unique(
            strata, return_inverse=True, return_counts=True
        )
        n_strata = len(unique)
        weights = 1.0 / (counts[inverse].astype(np.float64) * n_strata)
        balanced_delta = float(100.0 * np.sum(weights * diff))
        result[name] = {
            "delta_pp_stratum_balanced": balanced_delta,
            "permutation_p": stratified_paired_permutation_p(
                diff, strata, seed=PERMUTATION_SEED
            ),
            "n_strata": int(n_strata),
        }
    return result


def cluster_model_recall(
    hits: dict[str, np.ndarray],
    clusters: np.ndarray,
    n_clusters: int,
) -> dict[int, dict]:
    clusters = np.asarray(clusters, dtype=np.int64)
    output = {}
    for cluster_id in range(int(n_clusters)):
        mask = clusters == cluster_id
        n = int(mask.sum())
        models = {}
        for model, values in hits.items():
            values = np.asarray(values, dtype=bool)
            count = int(values[mask].sum())
            models[model] = {
                "hits": count,
                "recall10": float(count / n) if n else None,
            }
        output[cluster_id] = {"n": n, "models": models}
    return output


def unique_hit_distribution(
    hits: dict[str, np.ndarray],
    model_names: tuple[str, ...],
    clusters: np.ndarray,
    n_clusters: int,
) -> dict:
    clusters = np.asarray(clusters, dtype=np.int64)
    output = {}
    for model in model_names:
        own = np.asarray(hits[model], dtype=bool)
        other = np.zeros_like(own)
        for other_model in model_names:
            if other_model != model:
                other |= np.asarray(hits[other_model], dtype=bool)
        unique = own & ~other
        by_cluster = {}
        for cluster_id in range(int(n_clusters)):
            by_cluster[int(cluster_id)] = int(
                np.sum(unique & (clusters == cluster_id))
            )
        output[model] = {
            "unique_total": int(unique.sum()),
            "by_cluster": by_cluster,
        }
    return output


def load_model_hits():
    hits = {}
    global_row = None
    target_item = None
    for model in MODEL_ORDER:
        path = PER_SAMPLE_DIR / f"{model}_top10_hits.npz"
        with np.load(path, allow_pickle=False) as data:
            rows = np.asarray(data["global_row"], dtype=np.int64)
            targets = np.asarray(data["target_item"], dtype=np.int64)
            array = np.asarray(data["hit_top10"], dtype=bool)
            if global_row is None:
                global_row = rows
                target_item = targets
            else:
                if not np.array_equal(global_row, rows):
                    raise ValueError(f"global_row mismatch for {model}")
                if not np.array_equal(target_item, targets):
                    raise ValueError(f"target_item mismatch for {model}")
            hits[model] = array
    if not np.array_equal(global_row, np.arange(len(global_row), dtype=np.int64)):
        raise ValueError("global_row is not contiguous")
    return hits, global_row, target_item


def _json_ready(obj):
    if isinstance(obj, dict):
        return {str(k): _json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_ready(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def run_analysis() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data = load_data_and_resources()
    resources = data["resources"]
    train_pairs = data["train_pairs"]
    test_pairs = data["test_pairs"]
    hits, global_row, target_item = load_model_hits()
    if not np.array_equal(target_item, test_pairs[:, 1]):
        raise ValueError(
            "per-sample target_item order does not match test.parquet pairs"
        )
    print(
        f"[rq2rel] train_pairs={len(train_pairs)} test_pairs={len(test_pairs)} "
        f"metadata brand/category/price="
        f"{resources['metadata']['brand_items']}/"
        f"{resources['metadata']['category_items']}/"
        f"{resources['metadata']['price_items']} "
        f"users={resources['baskets']['n_users']} "
        f"unique_copurchase_edges={len(resources['baskets']['pair_cooc'])}",
        flush=True,
    )
    train_raw = build_pair_feature_matrix(train_pairs, resources)
    test_raw = build_pair_feature_matrix(test_pairs, resources)
    train_imp, test_imp, imputation = impute_features(train_raw, test_raw)
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_imp)
    test_scaled = scaler.transform(test_imp)
    if not (np.isfinite(train_scaled).all() and np.isfinite(test_scaled).all()):
        raise RuntimeError("non-finite scaled features")
    raw_train_summary = {
        name: {
            "mean": float(np.nanmean(train_raw[:, idx])),
            "std": float(np.nanstd(train_raw[:, idx])),
            "min": float(np.nanmin(train_raw[:, idx])),
            "max": float(np.nanmax(train_raw[:, idx])),
            "median": float(np.nanmedian(train_raw[:, idx])),
        }
        for idx, name in enumerate(FEATURE_NAMES)
    }
    print(
        "[rq2rel] feature missing rates train="
        + json.dumps(imputation["missing_rate_train"])
        + " test="
        + json.dumps(imputation["missing_rate_test"]),
        flush=True,
    )
    selection = select_kmeans_k(train_scaled)
    selected_k = selection["selected_k"]
    final_model = KMeans(
        n_clusters=selected_k,
        n_init=N_INIT,
        max_iter=300,
        tol=1e-4,
        random_state=KMEANS_SEED,
        algorithm="lloyd",
    ).fit(train_scaled)
    train_labels_old = final_model.labels_
    test_labels_old = final_model.predict(test_scaled)
    sizes = np.bincount(train_labels_old, minlength=selected_k)
    order = np.argsort(-sizes, kind="stable")
    old_to_new = {int(old): int(new) for new, old in enumerate(order)}
    train_clusters = np.asarray(
        [old_to_new[int(x)] for x in train_labels_old], dtype=np.int64
    )
    test_clusters = np.asarray(
        [old_to_new[int(x)] for x in test_labels_old], dtype=np.int64
    )
    centers_raw = np.vstack([
        train_imp[train_clusters == cid].mean(axis=0)
        for cid in range(selected_k)
    ])
    centers_scaled = final_model.cluster_centers_[order]
    train_sizes = np.bincount(train_clusters, minlength=selected_k)
    test_sizes = np.bincount(test_clusters, minlength=selected_k)
    print(
        "[rq2rel] selected_k="
        + str(selected_k)
        + " train_sizes="
        + str(train_sizes.tolist())
        + " test_sizes="
        + str(test_sizes.tolist()),
        flush=True,
    )

    # Recall tables.
    recall = cluster_model_recall(hits, test_clusters, selected_k)
    overall = {}
    for model in MODEL_ORDER:
        count = int(hits[model].sum())
        overall[model] = {
            "hits": count,
            "recall10": float(hits[model].mean()),
        }
    unique = unique_hit_distribution(
        hits, SINGLE_MODELS, test_clusters, selected_k
    )
    cluster_sizes = {
        cid: int(np.sum(test_clusters == cid))
        for cid in range(selected_k)
    }
    unique_distribution_tests = {}
    n_test = len(test_clusters)
    for model in SINGLE_MODELS:
        observed = np.asarray(
            [unique[model]["by_cluster"][cid] for cid in range(selected_k)],
            dtype=np.float64,
        )
        expected = (
            np.asarray([cluster_sizes[cid] for cid in range(selected_k)], dtype=np.float64)
            * unique[model]["unique_total"] / n_test
        )
        stat, pvalue = chisquare(observed, expected)
        unique_distribution_tests[model] = {
            "chi2": float(stat),
            "pvalue": float(pvalue),
            "enrichment": {
                str(cid): float(
                    (unique[model]["by_cluster"][cid] / unique[model]["unique_total"])
                    / (cluster_sizes[cid] / n_test)
                )
                if unique[model]["unique_total"] and cluster_sizes[cid]
                else None
                for cid in range(selected_k)
            },
        }

    # Control strata: target item, target popularity bin, history-length bin.
    target_popularity = np.asarray(
        [
            resources["transitions"]["target_counts"].get(int(t), 0)
            for t in target_item
        ],
        dtype=np.int64,
    )
    pop_edges = np.unique(
        np.quantile(target_popularity, [0.25, 0.5, 0.75], method="linear")
    )
    pop_bins = np.searchsorted(pop_edges, target_popularity, side="right")
    hist_edges = np.unique(
        np.quantile(
            data["test_history_lengths"],
            [0.25, 0.5, 0.75],
            method="linear",
        )
    )
    hist_bins = np.searchsorted(
        hist_edges, data["test_history_lengths"], side="right"
    )
    pop_history_strata = pop_bins * (len(hist_edges) + 1) + hist_bins

    model_pair_tests = {}
    for pair_a, pair_b in ALL_MODEL_PAIRS:
        pair_tests = {}
        for cid in range(selected_k):
            mask = test_clusters == cid
            pair_tests[str(cid)] = stratified_control_test(
                hits[pair_a][mask],
                hits[pair_b][mask],
                target_items=target_item[mask],
                pop_history_strata=pop_history_strata[mask],
            )
        overall_test = stratified_control_test(
            hits[pair_a],
            hits[pair_b],
            target_items=target_item,
            pop_history_strata=pop_history_strata,
        )
        model_pair_tests[f"{pair_a}_vs_{pair_b}"] = {
            "a": pair_a,
            "b": pair_b,
            "overall": overall_test,
            "by_cluster": pair_tests,
        }

    # Top feature deviations of each cluster centre from the global mean.
    global_scaled_mean = train_scaled.mean(axis=0)
    cluster_profiles = []
    for cid in range(selected_k):
        deviations = centers_scaled[cid] - global_scaled_mean
        order_feat = np.argsort(-np.abs(deviations))
        cluster_profiles.append({
            "cluster": cid + 1,
            "cluster_id": cid,
            "train_n": int(train_sizes[cid]),
            "test_n": int(test_sizes[cid]),
            "test_share": float(test_sizes[cid] / n_test),
            "center_raw": {
                FEATURE_NAMES[i]: float(centers_raw[cid, i])
                for i in range(len(FEATURE_NAMES))
            },
            "center_scaled": {
                FEATURE_NAMES[i]: float(centers_scaled[cid, i])
                for i in range(len(FEATURE_NAMES))
            },
            "top_distinctive_features": [
                {
                    "feature": FEATURE_NAMES[idx],
                    "scaled_center_minus_global_mean": float(deviations[idx]),
                    "raw_mean": float(centers_raw[cid, idx]),
                }
                for idx in order_feat[:3]
            ],
        })

    input_files = {
        "train_parquet": {
            "path": str(TRAIN_PATH.relative_to(REPO)),
            "sha256": sha256(TRAIN_PATH),
        },
        "test_parquet": {
            "path": str(TEST_PATH.relative_to(REPO)),
            "sha256": sha256(TEST_PATH),
        },
        "embedding": {
            "path": str(EMBEDDING_PATH.relative_to(REPO)),
            "sha256": sha256(EMBEDDING_PATH),
        },
        "attributes_jsonl": {
            "path": str(ATTRIBUTES_PATH.relative_to(REPO)),
            "sha256": sha256(ATTRIBUTES_PATH),
        },
        "raw_metadata": {
            "path": str(RAW_META_PATH.relative_to(REPO)),
            "sha256": sha256(RAW_META_PATH),
        },
    }
    np.savez_compressed(
        OUT_DIR / "test_cluster_assignments.npz",
        global_row=global_row,
        target_item=target_item,
        cluster=test_clusters.astype(np.int32),
        target_popularity=target_popularity,
        history_length=data["test_history_lengths"],
        pop_history_stratum=pop_history_strata.astype(np.int32),
    )
    result = {
        "schema": "genrec.rq2.relation_preference.results/1",
        "dataset": "Amazon_2018_Instruments",
        "protocol": {
            "no_llm": True,
            "no_retraining": True,
            "feature_definitions": {
                "semantic_cosine": "cosine similarity of 768-d sentence_t5 content embeddings",
                "category_distance": "normalized hierarchical category path distance (LCA path length / (len_a+len_b)); missing -> train median",
                "brand_same": "1 if normalized brands equal and both present; missing -> train median",
                "price_log_ratio": "abs(log(price_A / price_B)) from available parsed metadata price; missing -> train median",
                "copurchase_lift": "basket co-purchase lift: cooc_users * n_users / (item_users_A * item_users_B), from unique items per training user sequence (history+target); zero if no co-occurrence",
                "neighbor_jaccard": "Jaccard similarity of training co-purchase neighbor sets; 0 when union empty",
                "next_dist_similarity": "1 - sqrt(JSD_base2) between empirical training next-item probability distributions of source A and source B; missing distribution -> train median",
                "transition_directionality": "abs(P(B|A) - P(A|B)) from empirical training transition conditional probabilities",
            },
            "clustering": {
                "standardization": "StandardScaler fit on training transition pairs",
                "kmeans": "sklearn KMeans lloyd, n_init=10, seed=42, k scanned 2..8",
                "silhouette_sample": min(SILHOUETTE_SAMPLE, len(train_pairs)),
                "stability_seeds": list(STABILITY_SEEDS),
                "selection_rule": selection["selection_rule"],
                "selected_k": selected_k,
                "cluster_order": "descending training cluster size; labels are cluster_id+1",
            },
            "behavior_data": "all behavior features use training split only; test pairs are assigned with learned training centers",
            "models": list(MODEL_ORDER),
            "control_strata": {
                "target_item": "exact target item identity",
                "popularity_history_length": (
                    "target-item training popularity quartile x test history "
                    "length quartile"
                ),
                "permutation_p": (
                    f"paired sign-flip permutation with equal-stratum weights, "
                    f"{PERMUTATION_SAMPLES} draws, seed {PERMUTATION_SEED}"
                ),
            },
        },
        "inputs": input_files,
        "data_summary": {
            "n_items": int(resources["metadata"]["n_items"]),
            "train_pairs": int(len(train_pairs)),
            "test_pairs": int(len(test_pairs)),
            "test_global_rows": len(global_row),
            "metadata_item_coverage": {
                k: int(resources["metadata"][k])
                for k in (
                    "brand_items",
                    "category_items",
                    "price_items",
                    "asin_items",
                )
            },
            "basket_users": int(resources["baskets"]["n_users"]),
            "unique_copurchase_edges": int(
                len(resources["baskets"]["pair_cooc"])
            ),
            "unique_directed_transitions": int(
                len(resources["transitions"]["transition_counts"])
            ),
            "feature_missing_rates": imputation,
            "raw_feature_summary_train": raw_train_summary,
        },
        "scaler": {
            "mean": {
                name: float(scaler.mean_[idx])
                for idx, name in enumerate(FEATURE_NAMES)
            },
            "scale": {
                name: float(scaler.scale_[idx])
                for idx, name in enumerate(FEATURE_NAMES)
            },
        },
        "k_selection": selection,
        "cluster_profiles": cluster_profiles,
        "cluster_sizes": {
            "train": {
                str(cid): int(train_sizes[cid])
                for cid in range(selected_k)
            },
            "test": {
                str(cid): int(test_sizes[cid])
                for cid in range(selected_k)
            },
        },
        "model_labels": MODEL_LABELS,
        "overall": overall,
        "clusters": {
            str(cid): {
                "cluster": cid + 1,
                "n": recall[cid]["n"],
                "models": recall[cid]["models"],
            }
            for cid in range(selected_k)
        },
        "unique_hits": unique,
        "unique_hit_distribution_tests": unique_distribution_tests,
        "model_pair_tests": model_pair_tests,
        "control_pairs": [
            {"a": a, "b": b} for a, b in CONTROL_PAIRS
        ],
        "elapsed_s": float(time.time() - t0),
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(
        json.dumps(_json_ready(result), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[rq2rel] wrote {out_path} in {time.time()-t0:.1f}s", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", default=True)
    parser.parse_args()
    result = run_analysis()
    print(
        json.dumps(
            {
                "selected_k": result["k_selection"]["selected_k"],
                "overall": result["overall"],
                "cluster_sizes": result["cluster_sizes"]["test"],
                "unique_totals": {
                    k: v["unique_total"]
                    for k, v in result["unique_hits"].items()
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
