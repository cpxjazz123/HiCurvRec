#!/usr/bin/env python3
"""Issue #1205: direct purchase-relation feature interaction analysis for RQ2 motifs.

No model retraining and no LLM are used.  The script reuses the frozen RQ2
24,772 test events, seven formal per-sample Top-10 hit NPZ arrays, and the
eight relation features defined in tools/research/rq2_relation_preference.py.
All thresholds and behavioural resources come from train.parquet only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

from tools.research import rq2_relation_preference as rp

REPO = _REPO_ROOT
OUT_DIR = REPO / "results/research/rq2_relation_feature_interaction"
LOGS_DIR = OUT_DIR / "logs"
ISSUE_DIR = REPO / "results/research/issue1205"
TRAIN_PATH = rp.TRAIN_PATH
TEST_PATH = rp.TEST_PATH
EMBEDDING_PATH = rp.EMBEDDING_PATH
ATTRIBUTES_PATH = rp.ATTRIBUTES_PATH
RAW_META_PATH = rp.RAW_META_PATH
PER_SAMPLE_DIR = rp.PER_SAMPLE_DIR
OFFICIAL_RESULTS_PATH = REPO / "results/research/rq2_full_pipeline/rq2_full_results.json"

FEATURE_NAMES = rp.FEATURE_NAMES
MODEL_ORDER = (
    "tiger",
    "full_graph",
    "p4",
    "k13",
    "c4",
    "uniform_fusion",
    "task_fusion",
)
MODEL_LABELS = {
    "tiger": "TIGER",
    "full_graph": "完整共购图",
    "p4": "四节点链 P4",
    "k13": "三叶星形 K1,3",
    "c4": "无弦四环 C4",
    "uniform_fusion": "均匀融合",
    "task_fusion": "任务导向融合",
}
FEATURE_LABELS = {
    "semantic_cosine": "语义余弦相似度",
    "category_distance": "类别层级距离",
    "brand_same": "同品牌",
    "price_log_ratio": "价格绝对对数比",
    "copurchase_lift": "共购 Lift",
    "neighbor_jaccard": "共购邻居 Jaccard",
    "next_dist_similarity": "下一商品分布相似度",
    "transition_directionality": "购买方向性差异",
}
SINGLE_MOTIFS = ("p4", "k13", "c4")
MOTIF_PAIRS = (("p4", "k13"), ("p4", "c4"), ("k13", "c4"))
BINARY_FEATURES = frozenset({"brand_same"})
LOG1P_FEATURES = frozenset({"copurchase_lift"})

MIN_GROUP_EVENTS = 30
MIN_GROUP_TARGETS = 10
FIXED_TARGET_VAR_TOL = 1e-12
N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 20261220
ALPHA = 0.05
SIGNIFICANCE_P = 0.05


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_ready(obj):
    if isinstance(obj, dict):
        return {str(k): _json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_ready(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, np.ndarray):
        return _json_ready(obj.tolist())
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    return obj


def _format_category_value(value: float) -> str:
    value = float(value)
    if value.is_integer():
        return str(int(value))
    return f"{value:g}"


def _transform_values(values: np.ndarray, feature_name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if feature_name in LOG1P_FEATURES:
        # Missing values remain NaN; non-missing feature values are >= 0.
        return np.log1p(arr)
    return arr


def fit_feature_thresholds(train_raw: np.ndarray) -> dict:
    """Fit fixed train-only thresholds; zero mass is always isolated first."""
    train = np.asarray(train_raw, dtype=np.float64)
    if train.ndim != 2 or train.shape[1] != len(FEATURE_NAMES):
        raise ValueError("train_raw must have shape [N, 8]")
    specs = {}
    for idx, name in enumerate(FEATURE_NAMES):
        vals = train[:, idx]
        finite = np.isfinite(vals)
        missing_train = int((~finite).sum())
        if name in BINARY_FEATURES:
            categories = sorted(float(x) for x in np.unique(vals[finite]))
            specs[name] = {
                "kind": "categorical",
                "categories": categories,
                "missing_train": missing_train,
            }
            continue
        finite_vals = vals[finite]
        has_zero = bool(np.any(finite_vals == 0.0))
        # Exact zero is a structural group for every continuous feature,
        # including features whose training transitions never hit exact zero
        # (notably copurchase_lift).  Thresholds still use train values only.
        if has_zero:
            zero_mask = finite_vals == 0.0
            nonzero_vals = finite_vals[~zero_mask]
            zero_train_count = int(zero_mask.sum())
        else:
            nonzero_vals = finite_vals
            zero_train_count = 0
        transformed_nonzero = _transform_values(nonzero_vals, name)
        transformed_nonzero = transformed_nonzero[np.isfinite(transformed_nonzero)]
        if transformed_nonzero.size == 0:
            thresholds = []
        elif np.all(transformed_nonzero == transformed_nonzero[0]):
            thresholds = []
        else:
            q = np.quantile(
                transformed_nonzero, [0.25, 0.5, 0.75], method="linear"
            )
            thresholds = sorted({float(x) for x in q if np.isfinite(x)})
        specs[name] = {
            "kind": "continuous",
            "transform": "log1p" if name in LOG1P_FEATURES else "identity",
            "zero_isolated": True,
            "has_zero": has_zero,
            "zero_train_count": zero_train_count,
            "nonzero_train_count": int(transformed_nonzero.size),
            "thresholds": thresholds,
            "missing_train": missing_train,
            "nonzero_train_min": (
                float(transformed_nonzero.min())
                if transformed_nonzero.size
                else None
            ),
            "nonzero_train_max": (
                float(transformed_nonzero.max())
                if transformed_nonzero.size
                else None
            ),
        }
    return specs


def assign_feature_groups(
    values: np.ndarray,
    spec: dict,
    feature_name: str,
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    labels = np.empty(values.shape[0], dtype=object)
    finite = np.isfinite(values)
    labels[~finite] = "missing"
    if spec["kind"] == "categorical":
        categories = [_format_category_value(x) for x in spec["categories"]]
        for idx in np.flatnonzero(finite):
            label = _format_category_value(values[idx])
            if label not in categories:
                # Keep unseen values explicit rather than silently re-binning.
                categories.append(label)
            labels[idx] = label
        return labels

    finite_idx = np.flatnonzero(finite)
    if spec.get("zero_isolated", spec["has_zero"]):
        zero_mask = values[finite_idx] == 0.0
        labels[finite_idx[zero_mask]] = "zero"
        nonzero_idx = finite_idx[~zero_mask]
    else:
        nonzero_idx = finite_idx
    if nonzero_idx.size:
        transformed = _transform_values(values[nonzero_idx], feature_name)
        thresholds = np.asarray(spec["thresholds"], dtype=np.float64)
        if thresholds.size == 0:
            labels[nonzero_idx] = "nonzero"
        else:
            bins = np.searchsorted(thresholds, transformed, side="left")
            for bin_idx in range(thresholds.size + 1):
                mask = bins == bin_idx
                if np.any(mask):
                    labels[nonzero_idx[mask]] = f"Q{bin_idx + 1}"
    return labels


def group_order_for_feature(spec: dict, labels: np.ndarray) -> list[str]:
    observed = set(str(x) for x in np.unique(labels))
    if spec["kind"] == "categorical":
        order = [_format_category_value(x) for x in spec["categories"]]
    else:
        order = []
        include_zero = bool(spec.get("zero_isolated", spec["has_zero"])) and (
            "zero" in observed or spec.get("zero_train_count", 0) > 0
        )
        if include_zero:
            order.append("zero")
        if spec["thresholds"]:
            order.extend(
                f"Q{i}" for i in range(1, len(spec["thresholds"]) + 2)
            )
        else:
            order.append("nonzero")
    if "missing" in observed or spec.get("missing_train", 0) > 0:
        if "missing" not in order:
            order.append("missing")
    for label in sorted(observed):
        if label not in order:
            order.append(label)
    return order


def load_model_hits(per_sample_dir: Path, expected_targets: np.ndarray):
    per_sample_dir = Path(per_sample_dir)
    expected_targets = np.asarray(expected_targets, dtype=np.int64)
    hits = {}
    global_row = None
    target_item = None
    file_audit = {}
    for model in MODEL_ORDER:
        path = per_sample_dir / f"{model}_top10_hits.npz"
        if not path.is_file():
            raise ValueError(f"missing per-sample hit file: {path}")
        with np.load(path, allow_pickle=False) as data:
            required = {"global_row", "target_item", "hit_top10"}
            if not required.issubset(set(data.files)):
                raise ValueError(f"missing keys in {path}: {data.files}")
            rows = np.asarray(data["global_row"], dtype=np.int64)
            targets = np.asarray(data["target_item"], dtype=np.int64)
            hit = np.asarray(data["hit_top10"], dtype=bool)
            if hit.ndim != 1 or len(rows) != len(hit) or len(targets) != len(hit):
                raise ValueError(f"shape mismatch in {path}")
            if global_row is None:
                global_row = rows
                target_item = targets
            else:
                if not np.array_equal(global_row, rows):
                    raise ValueError(f"global_row mismatch for {model}")
                if not np.array_equal(target_item, targets):
                    raise ValueError(f"target_item mismatch for {model}")
            hits[model] = hit
        try:
            path_relative = str(path.relative_to(REPO))
        except ValueError:
            path_relative = str(path)
        file_audit[model] = {
            "path": str(path),
            "path_relative": path_relative,
            "sha256": sha256_file(path),
            "hit_count": int(hit.sum()),
        }
    n_expected = len(expected_targets)
    if len(global_row) != n_expected:
        raise ValueError(
            f"per-sample length {len(global_row)} != expected {n_expected}"
        )
    if not np.array_equal(global_row, np.arange(n_expected, dtype=np.int64)):
        raise ValueError("global_row is not contiguous 0..N-1")
    if not np.array_equal(target_item, expected_targets):
        raise ValueError("per-sample target_item does not match test targets")
    audit = {
        "n_events": int(n_expected),
        "global_row_contiguous": True,
        "target_items_equal_test_targets": True,
        "hit_counts": {m: int(hits[m].sum()) for m in MODEL_ORDER},
        "per_file": file_audit,
    }
    return hits, target_item, audit


def validate_official_hit_counts(hit_counts: dict, official: dict) -> dict:
    groups = official.get("groups")
    if not isinstance(groups, dict):
        raise ValueError("official results missing groups mapping")
    observed = {m: int(hit_counts[m]) for m in MODEL_ORDER}
    formal_counts = {}
    diagnostic_counts = {}
    mismatches = []
    for model in MODEL_ORDER:
        if model not in groups:
            raise ValueError(f"official results missing model group {model}")
        group = groups[model]
        formal_full = group["formal"]["layer_hits"]["full"]
        diag_hit = group["diagnostic_predictions"]["predicted_hit_at_10"]
        formal_counts[model] = int(formal_full)
        diagnostic_counts[model] = int(diag_hit)
        if observed[model] != int(formal_full):
            mismatches.append(
                {"model": model, "observed": observed[model], "formal": int(formal_full)}
            )
        if observed[model] != int(diag_hit):
            mismatches.append(
                {
                    "model": model,
                    "observed": observed[model],
                    "diagnostic": int(diag_hit),
                }
            )
    if mismatches:
        raise ValueError(f"official hit count mismatch: {mismatches}")
    return {
        "all_match": True,
        "observed_counts": observed,
        "formal_counts": formal_counts,
        "diagnostic_counts": diagnostic_counts,
    }


def summarize_group_recalls(
    groups: np.ndarray,
    hits: dict,
    models=MODEL_ORDER,
    group_order=None,
) -> dict:
    groups = np.asarray(groups, dtype=object)
    n = len(groups)
    if group_order is None:
        order = sorted(set(str(x) for x in groups))
    else:
        order = [str(x) for x in group_order]
        unknown = set(str(x) for x in np.unique(groups)) - set(order)
        if unknown:
            raise ValueError(f"group labels not in group_order: {sorted(unknown)}")
    out = {"n_events": int(n), "groups": {}, "overall": {}}
    total_hits = {}
    total_n = 0
    for group in order:
        mask = np.asarray([str(x) == group for x in groups], dtype=bool)
        count = int(mask.sum())
        total_n += count
        model_hits = {}
        model_recall = {}
        for model in models:
            hit_count = int(np.asarray(hits[model], dtype=bool)[mask].sum())
            model_hits[model] = hit_count
            model_recall[model] = float(hit_count / count) if count else None
            total_hits[model] = total_hits.get(model, 0) + hit_count
        out["groups"][group] = {
            "n": count,
            "model_hits": model_hits,
            "model_recall10": model_recall,
        }
    if total_n != n:
        raise AssertionError("group coverage does not sum to n_events")
    overall_hits = {
        model: int(np.asarray(hits[model], dtype=bool).sum()) for model in models
    }
    for model in models:
        if total_hits[model] != overall_hits[model]:
            raise AssertionError(f"group hit conservation failed for {model}")
    out["overall"] = {
        "n": int(n),
        "model_hits": overall_hits,
        "model_recall10": {
            model: float(overall_hits[model] / n) if n else None
            for model in models
        },
    }
    out["conservation"] = {"n_events_match": True, "all_model_hits_match": True}
    return out


def pairwise_group_summary(
    groups: np.ndarray,
    hits: dict,
    m: str,
    n_model: str,
    group_order=None,
) -> dict:
    groups = np.asarray(groups, dtype=object)
    m_hit = np.asarray(hits[m], dtype=bool)
    n_hit = np.asarray(hits[n_model], dtype=bool)
    diff = m_hit.astype(np.int8) - n_hit.astype(np.int8)
    if group_order is None:
        order = sorted(set(str(x) for x in groups))
    else:
        order = [str(x) for x in group_order]
    out = {
        "model_m": m,
        "model_n": n_model,
        "groups": {},
        "overall": {},
    }
    all_m_only = 0
    all_n_only = 0
    all_both = 0
    all_neither = 0
    for group in order:
        mask = np.asarray([str(x) == group for x in groups], dtype=bool)
        count = int(mask.sum())
        m_only = int(np.sum(mask & (diff == 1)))
        n_only = int(np.sum(mask & (diff == -1)))
        both = int(np.sum(mask & m_hit & n_hit))
        neither = int(np.sum(mask & ~m_hit & ~n_hit))
        if m_only + n_only + both + neither != count:
            raise AssertionError(f"discordant decomposition failed for {group}")
        all_m_only += m_only
        all_n_only += n_only
        all_both += both
        all_neither += neither
        mean_diff = (
            float((m_only - n_only) / count) if count else None
        )
        out["groups"][group] = {
            "n": count,
            "m_only": m_only,
            "n_only": n_only,
            "both": both,
            "neither": neither,
            "mean_m": float(m_hit[mask].mean()) if count else None,
            "mean_n": float(n_hit[mask].mean()) if count else None,
            "mean_diff": mean_diff,
            "diff_pp": (100.0 * mean_diff) if mean_diff is not None else None,
        }
    overall_n = len(groups)
    overall_m_only = int(np.sum(diff == 1))
    overall_n_only = int(np.sum(diff == -1))
    overall_both = int(np.sum(m_hit & n_hit))
    overall_neither = int(np.sum(~m_hit & ~n_hit))
    if (
        overall_m_only != all_m_only
        or overall_n_only != all_n_only
        or overall_both != all_both
        or overall_neither != all_neither
    ):
        raise AssertionError("pairwise group conservation failed")
    overall_mean = float(diff.mean()) if overall_n else None
    out["overall"] = {
        "n": int(overall_n),
        "m_only": overall_m_only,
        "n_only": overall_n_only,
        "both": overall_both,
        "neither": overall_neither,
        "mean_m": float(m_hit.mean()) if overall_n else None,
        "mean_n": float(n_hit.mean()) if overall_n else None,
        "mean_diff": overall_mean,
        "diff_pp": (100.0 * overall_mean) if overall_mean is not None else None,
        "conservation_ok": True,
    }
    return out


def holm_adjust(values) -> list[float | None]:
    indexed = []
    for idx, value in enumerate(values):
        if value is None:
            indexed.append((idx, None))
        else:
            p = float(value)
            if not np.isfinite(p):
                indexed.append((idx, None))
            else:
                indexed.append((idx, min(1.0, max(0.0, p))))
    valid = [(idx, p) for idx, p in indexed if p is not None]
    adjusted = [None] * len(values)
    if not valid:
        return adjusted
    valid.sort(key=lambda item: item[1])
    m = len(valid)
    running = 0.0
    for rank, (idx, p) in enumerate(valid, start=1):
        adj = min(1.0, (m - rank + 1) * p)
        running = max(running, adj)
        adjusted[idx] = min(1.0, running)
    return adjusted


def make_target_cluster_bootstrap(
    targets,
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    targets = np.asarray(targets, dtype=np.int64)
    cluster_ids, cluster_codes = np.unique(targets, return_inverse=True)
    n_clusters = len(cluster_ids)
    rng = np.random.default_rng(int(seed))
    weights = np.zeros((int(n_bootstrap), n_clusters), dtype=np.float64)
    for b in range(int(n_bootstrap)):
        draw = rng.integers(0, n_clusters, size=n_clusters)
        np.add.at(weights[b], draw, 1.0)
    return {
        "cluster_ids": cluster_ids,
        "cluster_codes": cluster_codes,
        "weights": weights,
        "n_clusters": int(n_clusters),
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
    }


def bootstrap_group_means(
    values: np.ndarray,
    groups: np.ndarray,
    targets: np.ndarray,
    groups_used,
    *,
    bootstrap_weights: np.ndarray | None = None,
    cluster_ids: np.ndarray | None = None,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    values = np.asarray(values, dtype=np.float64)
    groups = np.asarray(groups, dtype=object)
    targets = np.asarray(targets, dtype=np.int64)
    groups_used = [str(g) for g in groups_used]
    if bootstrap_weights is None:
        boot = make_target_cluster_bootstrap(
            targets, n_bootstrap=n_bootstrap, seed=seed
        )
        bootstrap_weights = boot["weights"]
        cluster_ids = boot["cluster_ids"]
    else:
        if cluster_ids is None:
            cluster_ids = np.unique(targets)
        cluster_ids = np.asarray(cluster_ids, dtype=np.int64)
        bootstrap_weights = np.asarray(bootstrap_weights, dtype=np.float64)
    codes = np.searchsorted(cluster_ids, targets)
    if (
        codes.size
        and (codes.max() >= len(cluster_ids) or np.any(cluster_ids[codes] != targets))
    ):
        raise ValueError("targets do not map to cluster_ids")
    group_to_idx = {g: i for i, g in enumerate(groups_used)}
    label_list = [str(x) for x in groups]
    idx = np.array([group_to_idx.get(x, -1) for x in label_list], dtype=np.int64)
    valid = idx >= 0
    k = len(groups_used)
    n_clusters = len(cluster_ids)
    sums = np.zeros((n_clusters, k), dtype=np.float64)
    counts = np.zeros((n_clusters, k), dtype=np.float64)
    if np.any(valid):
        np.add.at(sums, (codes[valid], idx[valid]), values[valid])
        np.add.at(counts, (codes[valid], idx[valid]), 1.0)
    total_sums = sums.sum(axis=0)
    total_counts = counts.sum(axis=0)
    point_means = {
        groups_used[i]: (
            float(total_sums[i] / total_counts[i]) if total_counts[i] > 0 else None
        )
        for i in range(k)
    }
    boot_sums = bootstrap_weights @ sums
    boot_counts = bootstrap_weights @ counts
    boot_means = np.full_like(boot_sums, np.nan, dtype=np.float64)
    nonzero = boot_counts > 0
    boot_means[nonzero] = boot_sums[nonzero] / boot_counts[nonzero]
    ci_low = {}
    ci_high = {}
    for i, group in enumerate(groups_used):
        col = boot_means[:, i]
        if np.any(np.isfinite(col)):
            lo, hi = np.nanpercentile(col, [2.5, 97.5])
            ci_low[group] = float(lo)
            ci_high[group] = float(hi)
        else:
            ci_low[group] = None
            ci_high[group] = None
    return {
        "groups": groups_used,
        "means": boot_means,
        "point_means": point_means,
        "ci_low": ci_low,
        "ci_high": ci_high,
    }


def group_heterogeneity_wald(
    diff: np.ndarray,
    groups: np.ndarray,
    clusters: np.ndarray,
    groups_used,
) -> dict:
    diff = np.asarray(diff, dtype=np.float64)
    groups = np.asarray(groups, dtype=object)
    clusters = np.asarray(clusters, dtype=np.int64)
    groups_used = [str(g) for g in groups_used]
    base = {
        "groups_used": groups_used,
        "n_events_total": int(len(diff)),
    }
    if len(groups_used) < 2:
        return {
            **base,
            "estimable": False,
            "reason": "fewer than two groups",
            "n_events": 0,
            "n_clusters": 0,
            "group_counts": {},
            "group_means": {},
            "group_se": {},
            "wald_stat": None,
            "df": None,
            "raw_p": None,
        }
    group_to_idx = {g: i for i, g in enumerate(groups_used)}
    labels = [str(x) for x in groups]
    idx = np.array([group_to_idx.get(x, -1) for x in labels], dtype=np.int64)
    mask = (idx >= 0) & np.isfinite(diff)
    if not np.any(mask):
        return {
            **base,
            "estimable": False,
            "reason": "no events in groups_used",
            "n_events": 0,
            "n_clusters": 0,
            "group_counts": {},
            "group_means": {},
            "group_se": {},
            "wald_stat": None,
            "df": None,
            "raw_p": None,
        }
    idx_used = idx[mask]
    d_used = diff[mask]
    clusters_used = clusters[mask]
    n = len(d_used)
    k = len(groups_used)
    counts = np.bincount(idx_used, minlength=k).astype(np.float64)
    if np.any(counts == 0):
        return {
            **base,
            "estimable": False,
            "reason": f"empty group(s): {[groups_used[i] for i in range(k) if counts[i] == 0]}",
            "n_events": int(n),
            "n_clusters": 0,
            "group_counts": {groups_used[i]: int(counts[i]) for i in range(k)},
            "group_means": {},
            "group_se": {},
            "wald_stat": None,
            "df": None,
            "raw_p": None,
        }
    X = np.zeros((n, k), dtype=np.float64)
    X[np.arange(n), idx_used] = 1.0
    beta = np.linalg.lstsq(X, d_used, rcond=None)[0]
    resid = d_used - X @ beta
    unique_clusters, cluster_idx = np.unique(clusters_used, return_inverse=True)
    g = len(unique_clusters)
    if g < 2:
        return {
            **base,
            "estimable": False,
            "reason": "fewer than two target clusters",
            "n_events": int(n),
            "n_clusters": int(g),
            "group_counts": {groups_used[i]: int(counts[i]) for i in range(k)},
            "group_means": {groups_used[i]: float(beta[i]) for i in range(k)},
            "group_se": {},
            "wald_stat": None,
            "df": None,
            "raw_p": None,
        }
    scores = np.zeros((g, k), dtype=np.float64)
    np.add.at(scores, cluster_idx, X * resid[:, None])
    bread = np.linalg.pinv(X.T @ X)
    meat = scores.T @ scores
    correction = (g / (g - 1.0)) * ((n - 1.0) / (n - k))
    cov = bread @ meat @ bread * correction
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    c = np.zeros((k - 1, k), dtype=np.float64)
    c[:, 0] = -1.0
    c[np.arange(k - 1), np.arange(1, k)] = 1.0
    delta = c @ beta
    vd = c @ cov @ c.T
    if np.max(np.abs(delta)) <= 1e-12:
        wald = 0.0
        raw_p = 1.0
    elif np.trace(vd) <= 1e-18:
        wald = float("inf")
        raw_p = 0.0
    else:
        wald = float(delta @ np.linalg.pinv(vd) @ delta)
        raw_p = float(chi2.sf(wald, df=k - 1)) if np.isfinite(wald) else 0.0
    return {
        **base,
        "estimable": True,
        "n_events": int(n),
        "n_clusters": int(g),
        "group_counts": {groups_used[i]: int(counts[i]) for i in range(k)},
        "group_means": {groups_used[i]: float(beta[i]) for i in range(k)},
        "group_se": {groups_used[i]: float(se[i]) for i in range(k)},
        "wald_stat": float(wald),
        "df": int(k - 1),
        "raw_p": raw_p,
        "cluster_robust_correction": float(correction),
    }


def interaction_effect_summary(
    diff: np.ndarray,
    groups: np.ndarray,
    clusters: np.ndarray,
    groups_used,
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    bootstrap_weights: np.ndarray | None = None,
    cluster_ids: np.ndarray | None = None,
    compute_bootstrap: bool = True,
) -> dict:
    wald = group_heterogeneity_wald(diff, groups, clusters, groups_used)
    out = dict(wald)
    if not wald["estimable"]:
        out.update(
            {
                "range_pp": None,
                "ci_low_pp": None,
                "ci_high_pp": None,
                "group_mean_ci_low": {},
                "group_mean_ci_high": {},
            }
        )
        return out
    means = wald["group_means"]
    range_val = max(means.values()) - min(means.values())
    out["range_pp"] = float(100.0 * range_val)
    out["group_mean_ci_low"] = {}
    out["group_mean_ci_high"] = {}
    if not compute_bootstrap:
        out["ci_low_pp"] = None
        out["ci_high_pp"] = None
        return out
    boot = bootstrap_group_means(
        diff,
        groups,
        clusters,
        groups_used,
        bootstrap_weights=bootstrap_weights,
        cluster_ids=cluster_ids,
        n_bootstrap=n_bootstrap,
        seed=bootstrap_seed,
    )
    b_means = boot["means"]
    if b_means.shape[0] == 0:
        out["ci_low_pp"] = None
        out["ci_high_pp"] = None
        return out
    valid_rep = np.sum(np.isfinite(b_means), axis=1) >= 2
    if np.any(valid_rep):
        ranges = (
            np.nanmax(b_means[valid_rep], axis=1)
            - np.nanmin(b_means[valid_rep], axis=1)
        ) * 100.0
        lo, hi = np.nanpercentile(ranges, [2.5, 97.5])
        out["ci_low_pp"] = float(lo)
        out["ci_high_pp"] = float(hi)
    else:
        out["ci_low_pp"] = None
        out["ci_high_pp"] = None
    out["group_mean_ci_low"] = boot["ci_low"]
    out["group_mean_ci_high"] = boot["ci_high"]
    return out


def fixed_target_interaction_fit(
    diff: np.ndarray,
    feature_values: np.ndarray,
    targets: np.ndarray,
    controls: np.ndarray,
    *,
    feature_is_binary: bool = False,
) -> dict:
    diff = np.asarray(diff, dtype=np.float64)
    feature_values = np.asarray(feature_values, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    controls = np.asarray(controls, dtype=np.float64)
    if controls.ndim == 1:
        controls = controls[:, None]
    n_total = len(diff)
    if (
        len(feature_values) != n_total
        or len(targets) != n_total
        or controls.shape[0] != n_total
    ):
        raise ValueError("fixed_target_interaction_fit input length mismatch")
    finite_feature = np.isfinite(feature_values)
    finite_controls = np.all(np.isfinite(controls), axis=1)
    base_valid = finite_feature & finite_controls & np.isfinite(diff)
    all_targets, all_inv = np.unique(targets, return_inverse=True)
    g_all = len(all_targets)
    counts = np.bincount(all_inv[base_valid], minlength=g_all).astype(np.float64)
    sums = np.bincount(
        all_inv[base_valid],
        weights=feature_values[base_valid],
        minlength=g_all,
    )
    sumsq = np.bincount(
        all_inv[base_valid],
        weights=feature_values[base_valid] ** 2,
        minlength=g_all,
    )
    means = np.zeros(g_all, dtype=np.float64)
    means[counts > 0] = sums[counts > 0] / counts[counts > 0]
    var = np.zeros(g_all, dtype=np.float64)
    var[counts > 0] = np.maximum(
        sumsq[counts > 0] / counts[counts > 0] - means[counts > 0] ** 2,
        0.0,
    )
    identifiable = (counts >= 2) & (var > FIXED_TARGET_VAR_TOL)
    valid = base_valid & identifiable[all_inv]
    n_events = int(valid.sum())
    n_targets = int(identifiable.sum())
    result = {
        "estimable": False,
        "n_events_total": int(n_total),
        "n_events": n_events,
        "n_targets": n_targets,
        "total_targets": int(g_all),
        "coverage": float(n_events / n_total) if n_total else None,
        "finite_feature_coverage": float(finite_feature.mean()) if n_total else None,
        "finite_controls_coverage": float(finite_controls.mean()) if n_total else None,
        "identifiable_coverage_given_base": (
            float(n_events / max(int(base_valid.sum()), 1))
            if n_total
            else None
        ),
        "target_variance_min": (
            float(var[identifiable].min()) if np.any(identifiable) else None
        ),
        "feature_is_binary": bool(feature_is_binary),
        "beta_feature": None,
        "se": None,
        "ci_low": None,
        "ci_high": None,
        "raw_p": None,
        "cluster_robust_se": None,
        "controls_dropped": [],
        "rank": 0,
        "within_r2": None,
    }
    if n_events < 3 or n_targets < 2:
        result["reason"] = "too few identifiable events or targets"
        return result
    targets_sub = targets[valid]
    diff_sub = diff[valid]
    feature_sub = feature_values[valid]
    controls_sub = controls[valid]
    uniq_targets, inv_sub = np.unique(targets_sub, return_inverse=True)
    g_sub = len(uniq_targets)
    cnt_sub = np.bincount(inv_sub).astype(np.float64)

    def demean(vec: np.ndarray) -> np.ndarray:
        s = np.bincount(inv_sub, weights=vec, minlength=g_sub)
        return vec - (s / cnt_sub)[inv_sub]

    d_t = demean(diff_sub)
    f_t = demean(feature_sub)
    if np.linalg.norm(f_t) <= 1e-12:
        result["reason"] = "feature has no within-target variation after demeaning"
        return result
    c_t = np.column_stack(
        [demean(controls_sub[:, j]) for j in range(controls_sub.shape[1])]
    )
    keep_ctrl = np.linalg.norm(c_t, axis=0) > 1e-12
    dropped = [int(j) for j in range(c_t.shape[1]) if not keep_ctrl[j]]
    c_keep = c_t[:, keep_ctrl]
    x = np.column_stack([f_t, c_keep]) if c_keep.shape[1] else f_t[:, None]
    rank = int(np.linalg.matrix_rank(x))
    if rank < x.shape[1]:
        result["reason"] = "rank deficient within-target design"
        result["rank"] = rank
        result["controls_dropped"] = dropped
        return result
    beta = np.linalg.lstsq(x, d_t, rcond=None)[0]
    resid = d_t - x @ beta
    k = x.shape[1]
    scores = np.zeros((g_sub, k), dtype=np.float64)
    np.add.at(scores, inv_sub, x * resid[:, None])
    bread = np.linalg.pinv(x.T @ x)
    meat = scores.T @ scores
    denom = n_events - g_sub - k
    if denom > 0:
        correction = (g_sub / (g_sub - 1.0)) * ((n_events - 1.0) / denom)
    else:
        correction = (g_sub / (g_sub - 1.0)) * ((n_events - 1.0) / (n_events - k))
    cov = bread @ meat @ bread * correction
    se_all = np.sqrt(np.maximum(np.diag(cov), 0.0))
    beta_f = float(beta[0])
    se_f = float(se_all[0])
    if se_f <= 1e-18:
        raw_p = 1.0 if abs(beta_f) <= 1e-12 else 0.0
        ci_low = beta_f
        ci_high = beta_f
    else:
        raw_p = float(2.0 * norm.sf(abs(beta_f / se_f)))
        z = float(norm.ppf(0.975))
        ci_low = beta_f - z * se_f
        ci_high = beta_f + z * se_f
    ss_tot = float(np.sum(d_t ** 2))
    ss_res = float(np.sum(resid ** 2))
    result.update(
        {
            "estimable": True,
            "beta_feature": beta_f,
            "se": se_f,
            "ci_low": float(ci_low),
            "ci_high": float(ci_high),
            "raw_p": raw_p,
            "cluster_robust_se": se_f,
            "controls_dropped": dropped,
            "rank": rank,
            "within_r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else None,
            "cluster_robust_correction": float(correction),
            "control_coefficients": {
                f"control_{j}": float(beta[j + 1])
                for j in range(c_keep.shape[1])
            },
        }
    )
    return result


def build_model_feature(train_raw, test_raw, feature_name):
    idx = FEATURE_NAMES.index(feature_name)
    train_vals = _transform_values(train_raw[:, idx], feature_name)
    test_vals = _transform_values(test_raw[:, idx], feature_name)
    if feature_name in BINARY_FEATURES:
        return test_vals, {
            "transform": "identity",
            "standardized": False,
            "train_mean": 0.0,
            "train_std": 1.0,
            "unit": "same_vs_different",
        }
    finite = np.isfinite(train_vals)
    if np.any(finite):
        mean = float(np.mean(train_vals[finite]))
        std = float(np.std(train_vals[finite]))
    else:
        mean = 0.0
        std = 1.0
    if not np.isfinite(std) or std <= 1e-12:
        std = 1.0
    scaled = (test_vals - mean) / std
    return scaled, {
        "transform": "log1p" if feature_name in LOG1P_FEATURES else "identity",
        "standardized": True,
        "train_mean": mean,
        "train_std": std,
        "unit": "pp_per_1_train_sd",
    }


def _load_titles() -> dict:
    titles = {}
    with ATTRIBUTES_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            item = int(str(row["item"]).split(":")[1])
            titles[item] = row.get("title")
    return titles


def _safe_price(value):
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _case_record(
    idx: int,
    *,
    feature_name: str,
    group_name: str,
    pair_name: str,
    m: str,
    n_model: str,
    case_type: str,
    test_frame: pd.DataFrame,
    test_pairs: np.ndarray,
    test_history_lengths: np.ndarray,
    raw_features: np.ndarray,
    groups_by_feature: dict,
    hits: dict,
    resources: dict,
    titles: dict,
    target_counts: dict,
    group_mean_d: float,
    repeated_flags: dict,
) -> dict:
    a, b = int(test_pairs[idx, 0]), int(test_pairs[idx, 1])
    meta = resources["metadata"]
    row = test_frame.iloc[int(idx)]
    raw_by_feature = {
        name: (
            None
            if not np.isfinite(raw_features[idx, j])
            else float(raw_features[idx, j])
        )
        for j, name in enumerate(FEATURE_NAMES)
    }
    history = row.get("history")
    history_items = (
        [int(x) for x in history] if history is not None else []
    )
    return {
        "global_row": int(idx),
        "user": int(row["user"]) if "user" in test_frame.columns else None,
        "source_item": a,
        "target_item": b,
        "source_title": titles.get(a),
        "target_title": titles.get(b),
        "source_category": meta["category"].get(a),
        "target_category": meta["category"].get(b),
        "source_brand": meta["brand"].get(a),
        "target_brand": meta["brand"].get(b),
        "source_price": _safe_price(meta["price"].get(a)),
        "target_price": _safe_price(meta["price"].get(b)),
        "history_length": int(test_history_lengths[idx]),
        "history": history_items,
        "repeated_purchase": repeated_flags["target_in_history"][idx],
        "target_equals_anchor": repeated_flags["target_equals_anchor"][idx],
        "feature_name": feature_name,
        "feature_value_raw": raw_by_feature[feature_name],
        "all_feature_values_raw": raw_by_feature,
        "group_name": group_name,
        "group_by_feature": {
            name: str(groups_by_feature[name][idx]) for name in FEATURE_NAMES
        },
        "motif_pair": [m, n_model],
        "pair_name": pair_name,
        "case_type": case_type,
        "group_mean_D": float(group_mean_d),
        "all_model_hits": {
            model: bool(hits[model][idx]) for model in MODEL_ORDER
        },
        "model_hit_m": bool(hits[m][idx]),
        "model_hit_n": bool(hits[n_model][idx]),
        "target_event_count": int(target_counts.get(b, 0)),
        "source_item_user_support": int(
            resources["baskets"]["item_user_counts"].get(a, 0)
        ),
        "source_transition_support": int(
            resources["transitions"]["source_counts"].get(a, 0)
        ),
    }


def _svg_escape(text) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def render_relative_delta_svg(figure_data: dict, output_path: Path) -> None:
    """Render a self-contained 8-panel SVG with group sizes and 95% CIs."""
    features = list(FEATURE_NAMES)
    all_vals = [0.0]
    for feature in features:
        rows = figure_data[feature]["groups"]
        for row in rows:
            for model in SINGLE_MOTIFS:
                item = row["values"][model]
                for key in ("delta_pp", "ci_low_pp", "ci_high_pp"):
                    value = item.get(key)
                    if value is not None and np.isfinite(value):
                        all_vals.append(float(value))
    ymin = min(all_vals)
    ymax = max(all_vals)
    span = max(ymax - ymin, 1.0)
    ymin -= 0.12 * span
    ymax += 0.12 * span

    width, height = 1500, 2050
    left, top = 85, 145
    panel_w, panel_h = 640, 405
    col_gap, row_gap = 95, 85
    colors = {"p4": "#1f77b4", "k13": "#d62728", "c4": "#2ca02c"}
    markers = {"p4": "circle", "k13": "square", "c4": "diamond"}
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="750" y="42" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="26" font-weight="700" fill="#111111">RQ2: Motif Recall@10 relative to Full Graph by purchase-relation feature group (percentage points, 95% target-cluster bootstrap CI)</text>',
        '<text x="750" y="72" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="15" fill="#444444">Group labels show n; zero and missing groups are explicit; issue #1205 fixed train-only quartile thresholds; points are paired hit differences (motif − Full Graph).</text>',
    ]
    # legend
    lx = 105
    for model in SINGLE_MOTIFS:
        label = {"p4": "P4 (四节点链)", "k13": "K1,3 (三叶星形)", "c4": "C4 (无弦四环)"}[model]
        parts.append(
            f'<line x1="{lx}" y1="103" x2="{lx+36}" y2="103" stroke="{colors[model]}" stroke-width="4"/>'
        )
        parts.append(
            f'<circle cx="{lx+18}" cy="103" r="5" fill="{colors[model]}"/>'
        )
        parts.append(
            f'<text x="{lx+45}" y="109" font-family="DejaVu Sans, Arial, sans-serif" font-size="15" fill="#111111">{_svg_escape(label)}</text>'
        )
        lx += 300
    for panel_idx, feature in enumerate(features):
        col = panel_idx % 2
        row_idx = panel_idx // 2
        x0 = left + col * (panel_w + col_gap)
        y0 = top + row_idx * (panel_h + row_gap)
        rows = figure_data[feature]["groups"]
        parts.append(
            f'<text x="{x0 + panel_w/2:.1f}" y="{y0 - 18}" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="18" font-weight="700" fill="#111111">{_svg_escape(feature)}</text>'
        )
        plot_left = x0 + 55
        plot_right = x0 + panel_w - 15
        plot_top = y0 + 16
        plot_bottom = y0 + panel_h - 84
        parts.append(
            f'<rect x="{plot_left}" y="{plot_top}" width="{plot_right-plot_left}" height="{plot_bottom-plot_top}" fill="#fbfbfb" stroke="#cccccc" stroke-width="1"/>'
        )

        def y_of(value):
            return plot_bottom - (value - ymin) / (ymax - ymin) * (plot_bottom - plot_top)

        zero_y = y_of(0.0)
        parts.append(
            f'<line x1="{plot_left}" y1="{zero_y:.1f}" x2="{plot_right}" y2="{zero_y:.1f}" stroke="#777777" stroke-width="1" stroke-dasharray="4 4"/>'
        )
        # y ticks
        for t in np.linspace(ymin, ymax, 5):
            ty = y_of(float(t))
            parts.append(
                f'<line x1="{plot_left-5}" y1="{ty:.1f}" x2="{plot_left}" y2="{ty:.1f}" stroke="#333333" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{plot_left-9}" y="{ty+4:.1f}" text-anchor="end" font-family="DejaVu Sans, Arial, sans-serif" font-size="11" fill="#333333">{t:.1f}</text>'
            )
        parts.append(
            f'<text x="{x0+14}" y="{(plot_top+plot_bottom)/2:.1f}" transform="rotate(-90 {x0+14} {(plot_top+plot_bottom)/2:.1f})" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="12" fill="#333333">Delta Recall@10 (pp)</text>'
        )
        n_groups = max(len(rows), 1)
        xs = np.linspace(plot_left + 40, plot_right - 35, n_groups) if n_groups > 1 else np.array([(plot_left + plot_right) / 2.0])
        offsets = {"p4": -12.0, "k13": 0.0, "c4": 12.0}
        # group labels rotated to fit
        for g_i, row in enumerate(rows):
            gx = xs[g_i]
            label = f'{row["label"]}\\nn={row["n"]}'
            if row.get("low_support"):
                label += "*"
            parts.append(
                f'<text x="{gx:.1f}" y="{plot_bottom+58}" text-anchor="end" transform="rotate(-28 {gx:.1f} {plot_bottom+58})" font-family="DejaVu Sans, Arial, sans-serif" font-size="10" fill="#333333">{_svg_escape(label)}</text>'
            )
        for model in SINGLE_MOTIFS:
            pts = []
            for g_i, row in enumerate(rows):
                item = row["values"][model]
                val = item.get("delta_pp")
                x = xs[g_i] + offsets[model]
                if val is None or not np.isfinite(val):
                    continue
                y = y_of(float(val))
                pts.append((x, y, item))
            if len(pts) >= 2:
                path = " ".join(
                    f'{x:.1f},{y:.1f}' for x, y, _ in pts
                )
                parts.append(
                    f'<polyline points="{path}" fill="none" stroke="{colors[model]}" stroke-width="2.2" opacity="0.9"/>'
                )
            elif len(pts) == 1:
                pass
            for x, y, item in pts:
                lo = item.get("ci_low_pp")
                hi = item.get("ci_high_pp")
                if lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi):
                    y_lo = y_of(float(lo))
                    y_hi = y_of(float(hi))
                    parts.append(
                        f'<line x1="{x:.1f}" y1="{y_lo:.1f}" x2="{x:.1f}" y2="{y_hi:.1f}" stroke="{colors[model]}" stroke-width="1.5" opacity="0.8"/>'
                    )
                    parts.append(
                        f'<line x1="{x-4:.1f}" y1="{y_lo:.1f}" x2="{x+4:.1f}" y2="{y_lo:.1f}" stroke="{colors[model]}" stroke-width="1.5"/>'
                    )
                    parts.append(
                        f'<line x1="{x-4:.1f}" y1="{y_hi:.1f}" x2="{x+4:.1f}" y2="{y_hi:.1f}" stroke="{colors[model]}" stroke-width="1.5"/>'
                    )
                marker = markers[model]
                if marker == "circle":
                    parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{colors[model]}" stroke="#ffffff" stroke-width="1"/>')
                elif marker == "square":
                    parts.append(f'<rect x="{x-4:.1f}" y="{y-4:.1f}" width="8" height="8" fill="{colors[model]}" stroke="#ffffff" stroke-width="1"/>')
                else:
                    parts.append(f'<polygon points="{x:.1f},{y-5:.1f} {x+5:.1f},{y:.1f} {x:.1f},{y+5:.1f} {x-5:.1f},{y:.1f}" fill="{colors[model]}" stroke="#ffffff" stroke-width="1"/>')
    parts.append('<text x="750" y="2028" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="12" fill="#555555">* low-support group (n &lt; 30 or target clusters &lt; 10); error bars are 95% CI from 1000 target-item cluster bootstraps. Generated by tools/research/rq2_relation_feature_interaction.py; no model retraining.</text>')
    parts.append("</svg>")
    output_path.write_text("\n".join(parts), encoding="utf-8")


def run_analysis() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ISSUE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("[issue1205] loading train/test frames and existing RQ2 relation resources...", flush=True)
    train_frame = pd.read_parquet(TRAIN_PATH)
    test_frame = pd.read_parquet(TEST_PATH)
    data = rp.load_data_and_resources()
    resources = data["resources"]
    train_pairs = np.asarray(data["train_pairs"], dtype=np.int64)
    test_pairs = np.asarray(data["test_pairs"], dtype=np.int64)
    test_history_lengths = np.asarray(data["test_history_lengths"], dtype=np.int64)
    if len(test_pairs) != len(test_frame):
        raise ValueError("test_pairs length does not match test.parquet")
    test_targets = test_pairs[:, 1].astype(np.int64)
    print(
        f"[issue1205] train_pairs={len(train_pairs)} test_events={len(test_pairs)} "
        f"unique_targets={len(np.unique(test_targets))}",
        flush=True,
    )

    print("[issue1205] loading and validating seven per-sample hit arrays...", flush=True)
    hits, target_item, alignment_audit = load_model_hits(
        PER_SAMPLE_DIR, test_targets
    )
    official = json.loads(OFFICIAL_RESULTS_PATH.read_text(encoding="utf-8"))
    official_check = validate_official_hit_counts(
        alignment_audit["hit_counts"], official
    )
    alignment_audit["official_count_check"] = official_check
    alignment_audit["test_parquet_sha256"] = sha256_file(TEST_PATH)
    alignment_audit["test_rows"] = int(len(test_frame))
    alignment_audit["test_targets_equal_test_frame"] = True
    if not np.array_equal(
        test_targets, test_frame["target"].astype(np.int64).to_numpy()
    ):
        raise ValueError("test_pairs target order does not match test.parquet")
    alignment_audit["official_results_sha256"] = sha256_file(OFFICIAL_RESULTS_PATH)
    alignment_audit["input_sha256"] = {
        "train_parquet": sha256_file(TRAIN_PATH),
        "test_parquet": sha256_file(TEST_PATH),
        "embedding": sha256_file(EMBEDDING_PATH),
        "attributes": sha256_file(ATTRIBUTES_PATH),
        "raw_meta": sha256_file(RAW_META_PATH),
        "official_results": sha256_file(OFFICIAL_RESULTS_PATH),
    }
    alignment_audit["model_order"] = list(MODEL_ORDER)

    # Explicit repeated-purchase / unseen-pair / support audit.
    test_histories = [
        [int(x) for x in (h if h is not None else [])]
        for h in test_frame["history"]
    ]
    test_anchors = np.asarray(
        [h[-1] if h else -1 for h in test_histories], dtype=np.int64
    )
    repeated_anchor = test_anchors == test_targets
    repeated_in_history = np.asarray(
        [int(t) in set(h) for h, t in zip(test_histories, test_targets)],
        dtype=bool,
    )
    repeated_before_anchor = np.asarray(
        [int(t) in set(h[:-1]) for h, t in zip(test_histories, test_targets)],
        dtype=bool,
    )
    transitions = resources["transitions"]
    baskets = resources["baskets"]
    transition_counts = transitions["transition_counts"]
    source_counts = transitions["source_counts"]
    target_counts = transitions["target_counts"]
    pair_cooc = baskets["pair_cooc"]
    item_users = baskets["item_user_counts"]
    unseen_directed = np.asarray(
        [transition_counts.get((int(a), int(b)), 0) == 0 for a, b in test_pairs],
        dtype=bool,
    )
    unseen_undirected = np.asarray(
        [
            pair_cooc.get(
                (int(min(a, b)), int(max(a, b))), 0
            ) == 0
            for a, b in test_pairs
        ],
        dtype=bool,
    )
    source_support = np.asarray(
        [source_counts.get(int(a), 0) for a in test_anchors], dtype=np.int64
    )
    target_support = np.asarray(
        [target_counts.get(int(b), 0) for b in test_targets], dtype=np.int64
    )
    source_user_support = np.asarray(
        [item_users.get(int(a), 0) for a in test_anchors], dtype=np.int64
    )
    target_user_support = np.asarray(
        [item_users.get(int(b), 0) for b in test_targets], dtype=np.int64
    )

    def _quantiles(values):
        arr = np.asarray(values, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return {"n": 0}
        q = np.quantile(finite, [0.0, 0.25, 0.5, 0.75, 1.0], method="linear")
        return {
            "n": int(finite.size),
            "min": float(q[0]),
            "q25": float(q[1]),
            "median": float(q[2]),
            "q75": float(q[3]),
            "max": float(q[4]),
            "mean": float(finite.mean()),
            "zeros": int(np.sum(finite == 0.0)),
        }

    repeated_audit = {
        "test_events": int(len(test_pairs)),
        "target_equals_anchor": {
            "count": int(repeated_anchor.sum()),
            "rate": float(repeated_anchor.mean()),
        },
        "target_in_history": {
            "count": int(repeated_in_history.sum()),
            "rate": float(repeated_in_history.mean()),
        },
        "target_before_anchor": {
            "count": int(repeated_before_anchor.sum()),
            "rate": float(repeated_before_anchor.mean()),
        },
        "unique_target_items": int(len(np.unique(test_targets))),
        "target_events_per_item": _quantiles(
            pd.Series(test_targets).value_counts().to_numpy()
        ),
        "training_unseen_pairs": {
            "directed_transition_pair_unseen_count": int(unseen_directed.sum()),
            "directed_transition_pair_unseen_rate": float(unseen_directed.mean()),
            "undirected_copurchase_pair_unseen_count": int(unseen_undirected.sum()),
            "undirected_copurchase_pair_unseen_rate": float(unseen_undirected.mean()),
            "source_has_no_train_transition_count": int((source_support == 0).sum()),
            "target_has_no_train_transition_count": int((target_support == 0).sum()),
        },
        "support_quantiles": {
            "source_transition_support": _quantiles(source_support),
            "target_transition_support": _quantiles(target_support),
            "source_item_user_support": _quantiles(source_user_support),
            "target_item_user_support": _quantiles(target_user_support),
        },
        "metadata_item_coverage": {
            key: int(resources["metadata"][key])
            for key in ("n_items", "brand_items", "category_items", "price_items", "asin_items")
        },
    }

    print("[issue1205] computing eight raw relation features (train and test)...", flush=True)
    train_raw = rp.build_pair_feature_matrix(train_pairs, resources)
    test_raw = rp.build_pair_feature_matrix(test_pairs, resources)
    thresholds = fit_feature_thresholds(train_raw)
    print("[issue1205] fitting train-only thresholds and assigning test groups...", flush=True)
    group_labels = {}
    group_orders = {}
    for idx, name in enumerate(FEATURE_NAMES):
        labels = assign_feature_groups(test_raw[:, idx], thresholds[name], name)
        group_labels[name] = labels
        group_orders[name] = group_order_for_feature(thresholds[name], labels)

    # Raw feature missing/range summaries (train and test).
    feature_audit = {}
    for idx, name in enumerate(FEATURE_NAMES):
        train_vals = train_raw[:, idx]
        test_vals = test_raw[:, idx]
        feature_audit[name] = {
            "train_missing_count": int(np.sum(~np.isfinite(train_vals))),
            "train_missing_rate": float(np.mean(~np.isfinite(train_vals))),
            "test_missing_count": int(np.sum(~np.isfinite(test_vals))),
            "test_missing_rate": float(np.mean(~np.isfinite(test_vals))),
            "train_quantiles": _quantiles(train_vals),
            "test_quantiles": _quantiles(test_vals),
        }
    thresholds_payload = {
        "schema": "genrec.rq2_relation_feature_interaction.thresholds/1",
        "issue": 1205,
        "train_only": True,
        "threshold_source": "train.parquet all rows (history[-1], target), non-missing values",
        "n_train_pairs": int(len(train_pairs)),
        "feature_specs": thresholds,
        "group_orders": group_orders,
        "feature_missing_audit": feature_audit,
        "low_support_rule": {
            "min_group_events": MIN_GROUP_EVENTS,
            "min_group_targets": MIN_GROUP_TARGETS,
        },
    }

    # Table 1 group summaries plus deltas and pairwise discordant decompositions.
    print("[issue1205] computing complete group recall tables and pairwise summaries...", flush=True)
    table1 = {}
    pairwise_all = {}
    low_support_by_feature = {}
    for name in FEATURE_NAMES:
        labels = group_labels[name]
        order = group_orders[name]
        summary = summarize_group_recalls(
            labels, hits, MODEL_ORDER, group_order=order
        )
        low_groups = []
        for group in order:
            mask = labels == group
            n_targets = int(len(np.unique(target_item[mask]))) if np.any(mask) else 0
            row = summary["groups"][group]
            row["n_target_clusters"] = n_targets
            row["low_support"] = bool(
                row["n"] < MIN_GROUP_EVENTS or n_targets < MIN_GROUP_TARGETS
            )
            if row["low_support"]:
                low_groups.append(group)
            row["single_motif_delta_vs_full_graph_pp"] = {}
            for motif in SINGLE_MOTIFS:
                rm = row["model_recall10"].get(motif)
                rf = row["model_recall10"].get("full_graph")
                row["single_motif_delta_vs_full_graph_pp"][motif] = (
                    float(100.0 * (rm - rf))
                    if rm is not None and rf is not None
                    else None
                )
        table1[name] = summary
        low_support_by_feature[name] = low_groups
        pairwise_all[name] = {}
        for m, n_model in MOTIF_PAIRS:
            pairwise_all[name][f"{m}_vs_{n_model}"] = pairwise_group_summary(
                labels, hits, m, n_model, group_order=order
            )

    # Target-cluster bootstrap weights shared across tests (seed fixed).
    print("[issue1205] building target-cluster bootstrap and interaction tests...", flush=True)
    boot = make_target_cluster_bootstrap(
        target_item, n_bootstrap=N_BOOTSTRAP, seed=BOOTSTRAP_SEED
    )
    boot_weights = boot["weights"]
    boot_cluster_ids = boot["cluster_ids"]
    main_tests = []
    supported_groups_by_feature = {}
    for name in FEATURE_NAMES:
        order = group_orders[name]
        table = table1[name]["groups"]
        supported = [
            g for g in order
            if table[g]["n"] > 0 and not table[g]["low_support"]
        ]
        supported_groups_by_feature[name] = supported
        labels = group_labels[name]
        for m, n_model in MOTIF_PAIRS:
            pair_name = f"{m}_vs_{n_model}"
            diff = hits[m].astype(np.int8) - hits[n_model].astype(np.int8)
            primary = interaction_effect_summary(
                diff,
                labels,
                target_item,
                supported,
                bootstrap_weights=boot_weights,
                cluster_ids=boot_cluster_ids,
                compute_bootstrap=True,
            )
            all_nonempty = [g for g in order if table[g]["n"] > 0]
            sensitivity = interaction_effect_summary(
                diff,
                labels,
                target_item,
                all_nonempty,
                compute_bootstrap=False,
            )
            main_tests.append(
                {
                    "feature": name,
                    "model_m": m,
                    "model_n": n_model,
                    "pair_name": pair_name,
                    "supported_groups": supported,
                    "low_support_groups": low_support_by_feature[name],
                    "n_supported_events": int(
                        sum(table[g]["n"] for g in supported)
                    ),
                    "primary": primary,
                    "sensitivity_all_nonempty_groups": sensitivity,
                }
            )
    main_raw_p = [item["primary"].get("raw_p") for item in main_tests]
    main_holm = holm_adjust(main_raw_p)
    for item, p_raw, p_adj in zip(main_tests, main_raw_p, main_holm):
        item["raw_p"] = p_raw
        item["holm_p"] = p_adj

    # Fixed-target analysis with standardized continuous features and three controls.
    print("[issue1205] computing fixed-target interaction slopes...", flush=True)
    source_anchors = test_pairs[:, 0]
    controls = np.column_stack(
        [
            np.log1p(
                np.asarray(
                    [item_users.get(int(a), 0) for a in source_anchors],
                    dtype=np.float64,
                )
            ),
            test_history_lengths.astype(np.float64),
            np.log1p(
                np.asarray(
                    [source_counts.get(int(a), 0) for a in source_anchors],
                    dtype=np.float64,
                )
            ),
        ]
    )
    control_names = [
        "log1p_source_item_user_popularity",
        "test_history_length",
        "log1p_source_transition_support",
    ]
    fixed_target_tests = []
    feature_model_info = {}
    for feature in FEATURE_NAMES:
        model_values, transform_info = build_model_feature(
            train_raw, test_raw, feature
        )
        feature_model_info[feature] = transform_info
        for m, n_model in MOTIF_PAIRS:
            pair_name = f"{m}_vs_{n_model}"
            diff = hits[m].astype(np.int8) - hits[n_model].astype(np.int8)
            fit = fixed_target_interaction_fit(
                diff,
                model_values,
                target_item,
                controls,
                feature_is_binary=feature in BINARY_FEATURES,
            )
            effect = {
                "feature": feature,
                "model_m": m,
                "model_n": n_model,
                "pair_name": pair_name,
                "feature_transform": transform_info,
                "controls": control_names,
                "fit": fit,
                "beta_pp": (
                    float(100.0 * fit["beta_feature"])
                    if fit["estimable"]
                    else None
                ),
                "se_pp": (
                    float(100.0 * fit["se"]) if fit["estimable"] else None
                ),
                "ci_low_pp": (
                    float(100.0 * fit["ci_low"]) if fit["estimable"] else None
                ),
                "ci_high_pp": (
                    float(100.0 * fit["ci_high"]) if fit["estimable"] else None
                ),
                "unit": transform_info["unit"],
            }
            fixed_target_tests.append(effect)
    fixed_raw_p = [item["fit"].get("raw_p") for item in fixed_target_tests]
    fixed_holm = holm_adjust(fixed_raw_p)
    for item, p_raw, p_adj in zip(fixed_target_tests, fixed_raw_p, fixed_holm):
        item["raw_p"] = p_raw
        item["holm_p"] = p_adj

    # Cases only when predeclared significance trigger fires.
    significant_main = [
        item for item in main_tests
        if item["holm_p"] is not None and item["holm_p"] < SIGNIFICANCE_P
    ]
    significant_fixed = [
        item for item in fixed_target_tests
        if item["holm_p"] is not None and item["holm_p"] < SIGNIFICANCE_P
    ]
    print(
        f"[issue1205] significant main={len(significant_main)} fixed_target={len(significant_fixed)}",
        flush=True,
    )
    titles = _load_titles()
    target_counts = {
        int(k): int(v) for k, v in pd.Series(test_targets).value_counts().items()
    }
    repeated_flags = {
        "target_in_history": repeated_in_history,
        "target_equals_anchor": repeated_anchor,
    }
    selected_cases = []
    for item in main_tests:
        main_sig = item["holm_p"] is not None and item["holm_p"] < SIGNIFICANCE_P
        fixed_match = next(
            (
                x
                for x in fixed_target_tests
                if x["feature"] == item["feature"]
                and x["model_m"] == item["model_m"]
                and x["model_n"] == item["model_n"]
            ),
            None,
        )
        fixed_sig = (
            fixed_match is not None
            and fixed_match["holm_p"] is not None
            and fixed_match["holm_p"] < SIGNIFICANCE_P
        )
        if not (main_sig or fixed_sig):
            continue
        feature = item["feature"]
        m, n_model = item["model_m"], item["model_n"]
        labels = group_labels[feature]
        diff = hits[m].astype(np.int8) - hits[n_model].astype(np.int8)
        supported = item["supported_groups"]
        if len(supported) < 2:
            continue
        group_means = item["primary"]["group_means"]
        sorted_groups = sorted(
            supported, key=lambda g: group_means[g]
        )
        high_group = sorted_groups[-1]
        low_group = sorted_groups[0]
        pair_cases = []
        for ctype, group_name, target_diff in (
            ("positive_m_only", high_group, 1),
            ("negative_n_only", low_group, -1),
        ):
            eligible = np.flatnonzero(
                (labels == group_name) & (diff == target_diff)
            )
            eligible = np.sort(eligible)
            for idx in eligible[:2]:
                pair_cases.append(
                    _case_record(
                        int(idx),
                        feature_name=feature,
                        group_name=group_name,
                        pair_name=item["pair_name"],
                        m=m,
                        n_model=n_model,
                        case_type=ctype,
                        test_frame=test_frame,
                        test_pairs=test_pairs,
                        test_history_lengths=test_history_lengths,
                        raw_features=test_raw,
                        groups_by_feature=group_labels,
                        hits=hits,
                        resources=resources,
                        titles=titles,
                        target_counts=target_counts,
                        group_mean_d=group_means[group_name],
                        repeated_flags=repeated_flags,
                    )
                )
        selected_cases.append(
            {
                "feature": feature,
                "pair_name": item["pair_name"],
                "model_m": m,
                "model_n": n_model,
                "main_holm_p": item["holm_p"],
                "fixed_target_holm_p": (
                    fixed_match["holm_p"] if fixed_match else None
                ),
                "high_group": high_group,
                "low_group": low_group,
                "cases": pair_cases,
            }
        )
    cases_payload = {
        "schema": "genrec.rq2_relation_feature_interaction.cases/1",
        "trigger": {
            "rule": "main Holm p < 0.05 OR fixed-target Holm p < 0.05",
            "main_significant_count": len(significant_main),
            "fixed_target_significant_count": len(significant_fixed),
            "trigger_met": bool(significant_main or significant_fixed),
        },
        "sampling_rule": "For each significant feature x motif pair, in the main-analyzable supported groups select the highest-mean-D group and take the first two m-only events by global_row; select the lowest-mean-D group and take the first two n-only events by global_row. Fewer are reported if unavailable. Cases are descriptive only and do not label purchase motivation.",
        "selected_groups": selected_cases,
        "n_selected_events": int(sum(len(g["cases"]) for g in selected_cases)),
    }

    # Figure data: each feature x group, single motif minus full_graph with bootstrap CI.
    print("[issue1205] computing relative-to-full-graph bootstrap CIs for figure...", flush=True)
    figure_data = {}
    for feature in FEATURE_NAMES:
        labels = group_labels[feature]
        order = group_orders[feature]
        rows = []
        for group in order:
            mask = labels == group
            row = {
                "label": group,
                "n": int(mask.sum()),
                "low_support": bool(table1[feature]["groups"][group]["low_support"]),
                "values": {},
            }
            for motif in SINGLE_MOTIFS:
                diff = hits[motif].astype(np.int8) - hits["full_graph"].astype(np.int8)
                boot_group = bootstrap_group_means(
                    diff,
                    labels,
                    target_item,
                    [group],
                    bootstrap_weights=boot_weights,
                    cluster_ids=boot_cluster_ids,
                )
                point = boot_group["point_means"][group]
                row["values"][motif] = {
                    "delta_pp": (
                        float(100.0 * point) if point is not None else None
                    ),
                    "ci_low_pp": (
                        float(100.0 * boot_group["ci_low"][group])
                        if boot_group["ci_low"][group] is not None
                        else None
                    ),
                    "ci_high_pp": (
                        float(100.0 * boot_group["ci_high"][group])
                        if boot_group["ci_high"][group] is not None
                        else None
                    ),
                }
            rows.append(row)
        figure_data[feature] = {"groups": rows}
    render_relative_delta_svg(
        figure_data, OUT_DIR / "figure_motif_relative_to_fullgraph.svg"
    )
    (OUT_DIR / "figure_data.json").write_text(
        json.dumps(_json_ready(figure_data), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (OUT_DIR / "thresholds.json").write_text(
        json.dumps(_json_ready(thresholds_payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (OUT_DIR / "alignment_audit.json").write_text(
        json.dumps(_json_ready(alignment_audit), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    results = {
        "schema": "genrec.rq2_relation_feature_interaction.results/1",
        "issue": 1205,
        "dataset": "Amazon_2018_Instruments",
        "analysis_type": "exploratory mechanism analysis; no model retraining; no LLM",
        "n_test_events": int(len(test_pairs)),
        "n_train_pairs_for_thresholds": int(len(train_pairs)),
        "model_order": list(MODEL_ORDER),
        "model_labels": MODEL_LABELS,
        "feature_names": list(FEATURE_NAMES),
        "feature_labels": FEATURE_LABELS,
        "single_motifs": list(SINGLE_MOTIFS),
        "motif_pairs": [list(x) for x in MOTIF_PAIRS],
        "bootstrap": {
            "n_bootstrap": N_BOOTSTRAP,
            "seed": BOOTSTRAP_SEED,
            "cluster_key": "target_item",
            "ci": "percentile 2.5/97.5",
        },
        "low_support_rule": {
            "min_group_events": MIN_GROUP_EVENTS,
            "min_group_targets": MIN_GROUP_TARGETS,
        },
        "alignment_audit": alignment_audit,
        "repeated_purchase_and_support_audit": repeated_audit,
        "thresholds": thresholds_payload,
        "feature_audit": feature_audit,
        "table1_group_recalls": table1,
        "pairwise_group_discordant": pairwise_all,
        "main_interaction_tests": main_tests,
        "fixed_target_interaction_tests": fixed_target_tests,
        "fixed_target_controls": control_names,
        "fixed_target_feature_transforms": feature_model_info,
        "cases": cases_payload,
        "figure_data": figure_data,
        "case_selection_rule": cases_payload["sampling_rule"],
        "elapsed_s": float(time.time() - t0),
    }
    results = _json_ready(results)
    (OUT_DIR / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (OUT_DIR / "cases.json").write_text(
        json.dumps(_json_ready(cases_payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (OUT_DIR / "feature_audit.json").write_text(
        json.dumps(_json_ready(feature_audit), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"[issue1205] done elapsed={results['elapsed_s']:.1f}s "
        f"main_tests={len(main_tests)} fixed_target_tests={len(fixed_target_tests)} "
        f"cases={cases_payload['n_selected_events']}",
        flush=True,
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-only", action="store_true")
    args = parser.parse_args()
    run_analysis()


if __name__ == "__main__":
    main()
