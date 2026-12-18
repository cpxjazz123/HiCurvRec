#!/usr/bin/env python3
"""Reproducible v49 diagnostic: SID prefix hierarchy versus independent validation
next-item reference groups across selected MotifGraphSID candidates.

Reference construction uses only results/stage0_build_parquet_2018/valid.parquet.
No test labels and no training-fusion events are used for the reference or for
evaluation.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diagnose_v46_reference_geometry as V46  # noqa: E402

SCALES = (5, 10, 20, 50, 100)
MAX_K = max(SCALES)
LEVELS = ("L1", "L2", "L3")
CANDIDATES = {
    "v3": {
        "arm": "TIGER_2018_motifgraphsid_v3_rq",
        "result": "STAGE3_RESULT_v3.json",
        "stats": "motifgraphsid_target_v3_stats.json",
    },
    "v38": {
        "arm": "TIGER_2018_motifgraphsid_v38_hyperbolic_rq",
        "result": "STAGE3_RESULT_v38_hyperbolic.json",
        "stats": "motifgraphsid_target_v38_hyperbolic_stats.json",
    },
    "v41": {
        "arm": "TIGER_2018_motifgraphsid_v41_hyperbolic_rq",
        "result": "STAGE3_RESULT_v41_hyperbolic.json",
        "stats": "motifgraphsid_target_v41_hyperbolic_stats.json",
    },
    "v44": {
        "arm": "TIGER_2018_motifgraphsid_v44_hyperbolic_rq",
        "result": "STAGE3_RESULT_v44_hyperbolic.json",
        "stats": "motifgraphsid_target_v44_hyperbolic_stats.json",
    },
    "v47": {
        "arm": "TIGER_2018_motifgraphsid_v47_hyperbolic_rq",
        "result": "STAGE3_RESULT_v47_hyperbolic.json",
        "stats": "motifgraphsid_target_v47_hyperbolic_stats.json",
    },
    "v48": {
        "arm": "TIGER_2018_motifgraphsid_v48_hyperbolic_rq",
        "result": "STAGE3_RESULT_v48_hyperbolic.json",
        "stats": "motifgraphsid_target_v48_hyperbolic_stats.json",
    },
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def to_py(value):
    if isinstance(value, dict):
        return {str(k): to_py(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_py(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return [to_py(v) for v in value.tolist()]
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def contingency_metrics(a: np.ndarray, b: np.ndarray) -> dict:
    """NMI (sqrt normalization) and ARI between two integer label vectors."""
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("label vectors must be aligned 1-D arrays")
    n = a.size
    if n == 0:
        raise ValueError("empty label vectors")
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    table = np.zeros((int(ai.max()) + 1, int(bi.max()) + 1), dtype=np.float64)
    np.add.at(table, (ai, bi), 1.0)
    row = table.sum(axis=1)
    col = table.sum(axis=0)
    pij = table / n
    pi = row / n
    pj = col / n
    nz = pij > 0
    mi = float((pij[nz] * np.log(pij[nz] / (pi[:, None] @ pj[None, :])[nz])).sum())
    ha = float(-(pi[pi > 0] * np.log(pi[pi > 0])).sum())
    hb = float(-(pj[pj > 0] * np.log(pj[pj > 0])).sum())
    denom = np.sqrt(max(ha * hb, 0.0))
    if denom <= 1e-15:
        nmi = 1.0 if (ha == 0.0 and hb == 0.0) else 0.0
    else:
        nmi = float(np.clip(mi / denom, 0.0, 1.0))
    sum_comb = float((table * (table - 1.0) / 2.0).sum())
    sum_row = float((row * (row - 1.0) / 2.0).sum())
    sum_col = float((col * (col - 1.0) / 2.0).sum())
    total_comb = n * (n - 1) / 2.0
    if total_comb <= 0.0:
        ari = 1.0
    else:
        expected = sum_row * sum_col / total_comb
        max_index = 0.5 * (sum_row + sum_col)
        ari_denom = max_index - expected
        if abs(ari_denom) <= 1e-15:
            ari = 1.0 if abs(sum_comb - expected) <= 1e-15 else 0.0
        else:
            ari = float((sum_comb - expected) / ari_denom)
    return {"nmi": nmi, "ari": ari, "n": int(n)}


def pair_fraction(labels: np.ndarray) -> float:
    counts = np.bincount(np.unique(labels, return_inverse=True)[1]).astype(np.float64)
    n = int(labels.size)
    if n < 2:
        return 0.0
    return float((counts * (counts - 1.0)).sum() / (n * (n - 1.0)))


def partition_counts(labels: np.ndarray) -> dict:
    _, inv = np.unique(labels, return_inverse=True)
    counts = np.bincount(inv).astype(np.int64)
    n = int(labels.size)
    order = np.sort(counts)
    return {
        "n_groups": int(counts.size),
        "n_singletons": int((counts == 1).sum()),
        "largest_fraction": float(counts.max() / n),
        "mean_group_size": float(counts.mean()),
        "p50_group_size": float(np.percentile(order, 50)),
        "p90_group_size": float(np.percentile(order, 90)),
        "max_group_size": int(counts.max()),
        "pair_fraction": pair_fraction(labels),
    }


def reference_edge_capture(
    labels: np.ndarray, ref_top: np.ndarray, scales=SCALES
) -> dict:
    """Fraction of directed reference top-k edges whose endpoints share a SID prefix."""
    out = {}
    n = int(labels.size)
    for k in scales:
        kk = min(int(k), ref_top.shape[1])
        same = labels[:, None] == labels[ref_top[:, :kk]]
        edges = int(same.sum())
        out[str(k)] = {
            "edge_count": edges,
            "possible_directed_edges": int(n * kk),
            "edge_capture": float(edges / float(n * kk)),
        }
    return out


def nested_edge_metrics(
    per_level_capture: dict,
    level_pair_fraction: dict,
    scales=SCALES,
) -> dict:
    out = {}
    for k in scales:
        key = str(k)
        caps = {lvl: per_level_capture[lvl][key]["edge_capture"] for lvl in LEVELS}
        nested = {}
        for coarse, fine in (("L1", "L2"), ("L2", "L3")):
            edge_retention = (
                caps[fine] / caps[coarse] if caps[coarse] > 1e-15 else None
            )
            pair_retention = (
                level_pair_fraction[fine] / level_pair_fraction[coarse]
                if level_pair_fraction[coarse] > 1e-15
                else None
            )
            lift = (
                edge_retention / pair_retention
                if edge_retention is not None
                and pair_retention is not None
                and pair_retention > 1e-15
                else None
            )
            nested[f"{coarse}_to_{fine}"] = {
                "edge_retention": edge_retention,
                "pair_retention": pair_retention,
                "lift": lift,
            }
        out[key] = nested
    return out


def reference_mutual_partition(ref_top: np.ndarray, k: int) -> tuple[np.ndarray, dict]:
    n = ref_top.shape[0]
    kk = min(int(k), ref_top.shape[1])
    rows = np.repeat(np.arange(n, dtype=np.int64), kk)
    cols = ref_top[:, :kk].astype(np.int64).ravel()
    adj = sparse.csr_matrix(
        (np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(n, n)
    )
    mutual = adj.multiply(adj.T).tocsr()
    mutual.eliminate_zeros()
    ncomp, labels = connected_components(mutual, directed=False)
    counts = np.bincount(labels)
    n_nonsingleton = int((counts > 1).sum())
    n_nonsingleton_items = int(counts[counts > 1].sum())
    stats = {
        "scale": int(k),
        "n_items": int(n),
        "n_components": int(ncomp),
        "largest_component_fraction": float(counts.max() / n),
        "non_singleton_components": n_nonsingleton,
        "non_singleton_items_fraction": float(n_nonsingleton_items / n),
        "mutual_undirected_edges": int(mutual.nnz // 2),
    }
    return labels, stats


def reference_mode_geometry(
    normalized_common: sparse.csr_matrix, level_labels: dict
) -> dict:
    """Exact reference-cosine within/across-mode geometry for each SID prefix level.

    normalized_common rows are unit L2 norm IDF-weighted transition profiles. All
    pair means are computed exactly from group row sums, without pair sampling.
    """
    n = normalized_common.shape[0]
    total_row = np.asarray(normalized_common.sum(axis=0)).ravel()
    self_sum = float(normalized_common.multiply(normalized_common).sum())
    total_distinct_ordered = float(total_row @ total_row) - self_sum
    total_distinct_pairs = float(n * (n - 1))
    if total_distinct_pairs <= 0:
        raise ValueError("need at least two items")

    within_ordered = {}
    within_count = {}
    group_stats = {}
    for lvl, labels in level_labels.items():
        _, inv = np.unique(labels, return_inverse=True)
        n_groups = int(inv.max()) + 1
        indicator = sparse.csr_matrix(
            (
                np.ones(n, dtype=np.float64),
                (inv, np.arange(n, dtype=np.int64)),
            ),
            shape=(n_groups, n),
        )
        group_sums = indicator @ normalized_common
        group_sq = float(group_sums.multiply(group_sums).sum())
        ordered = group_sq - self_sum
        counts = np.bincount(inv, minlength=n_groups).astype(np.float64)
        count = float((counts * (counts - 1.0)).sum())
        within_ordered[lvl] = ordered
        within_count[lvl] = count
        group_stats[lvl] = {
            "within_mean_reference_cosine": (
                float(ordered / count) if count > 0 else None
            ),
            "within_pair_fraction": float(count / total_distinct_pairs),
            "within_ordered_pair_count": count,
            "within_distinct_pair_count": float(count / 2.0),
        }

    l1 = within_ordered["L1"]
    l1_count = within_count["L1"]
    l2 = within_ordered["L2"]
    l2_count = within_count["L2"]
    l3 = within_ordered["L3"]
    l3_count = within_count["L3"]

    def _mean(total: float, count: float):
        return float(total / count) if count > 0 else None

    across_l1_sum = total_distinct_ordered - l1
    across_l1_count = total_distinct_pairs - l1_count
    sibling_l2_sum = l1 - l2
    sibling_l2_count = l1_count - l2_count
    sibling_l3_sum = l2 - l3
    sibling_l3_count = l2_count - l3_count

    means = {
        "all_distinct": _mean(total_distinct_ordered, total_distinct_pairs),
        "within_L1": _mean(l1, l1_count),
        "within_L2": _mean(l2, l2_count),
        "within_L3": _mean(l3, l3_count),
        "across_L1": _mean(across_l1_sum, across_l1_count),
        "siblings_L2_same_L1_diff_L2": _mean(sibling_l2_sum, sibling_l2_count),
        "siblings_L3_same_L2_diff_L3": _mean(sibling_l3_sum, sibling_l3_count),
    }

    def _gap(a, b):
        return None if a is None or b is None else float(a - b)

    def _ratio(a, b):
        if a is None or b is None or abs(b) <= 1e-15:
            return None
        return float(a / b)

    return {
        "reference_self_norm_sq_sum": self_sum,
        "levels": group_stats,
        "means": means,
        "separation": {
            "L1_within_minus_across_L1": _gap(means["within_L1"], means["across_L1"]),
            "L1_within_over_across_L1": _ratio(means["within_L1"], means["across_L1"]),
            "L2_within_minus_siblings": _gap(
                means["within_L2"], means["siblings_L2_same_L1_diff_L2"]
            ),
            "L2_within_over_siblings": _ratio(
                means["within_L2"], means["siblings_L2_same_L1_diff_L2"]
            ),
            "L2_within_minus_across_L1": _gap(means["within_L2"], means["across_L1"]),
            "L3_within_minus_siblings": _gap(
                means["within_L3"], means["siblings_L3_same_L2_diff_L3"]
            ),
            "L3_within_over_siblings": _ratio(
                means["within_L3"], means["siblings_L3_same_L2_diff_L3"]
            ),
            "L3_within_minus_across_L1": _gap(means["within_L3"], means["across_L1"]),
        },
        "pair_counts": {
            "all_distinct_ordered": float(total_distinct_pairs),
            "across_L1_ordered": float(across_l1_count),
            "siblings_L2_ordered": float(sibling_l2_count),
            "siblings_L3_ordered": float(sibling_l3_count),
        },
    }


def factorize_prefix_sid(item_ids: np.ndarray, sid: dict, level: int) -> np.ndarray:
    mapping: dict[tuple[int, ...], int] = {}
    inv = np.empty(len(item_ids), dtype=np.int64)
    for idx, item in enumerate(item_ids):
        key = tuple(int(x) for x in sid[str(int(item))][:level])
        code = mapping.get(key)
        if code is None:
            code = len(mapping)
            mapping[key] = code
        inv[idx] = code
    return inv


def self_test() -> None:
    a = np.array([0, 0, 1, 1], dtype=np.int64)
    b = np.array([0, 0, 1, 1], dtype=np.int64)
    same = contingency_metrics(a, b)
    assert abs(same["nmi"] - 1.0) < 1e-12 and abs(same["ari"] - 1.0) < 1e-12
    swapped = contingency_metrics(a, np.array([1, 1, 0, 0]))
    assert abs(swapped["nmi"] - 1.0) < 1e-12 and abs(swapped["ari"] - 1.0) < 1e-12
    uncorrelated = contingency_metrics(a, np.array([0, 1, 0, 1]))
    assert abs(uncorrelated["nmi"]) < 1e-12 and uncorrelated["ari"] < 0.0
    assert abs(pair_fraction(a) - 4.0 / 12.0) < 1e-12
    ref_top = np.array(
        [[1, 2], [0, 2], [0, 1], [0, 1]], dtype=np.int64
    )
    l1 = np.zeros(4, dtype=np.int64)
    l2 = np.array([0, 0, 1, 1], dtype=np.int64)
    cap1 = reference_edge_capture(l1, ref_top, scales=(2,))
    cap2 = reference_edge_capture(l2, ref_top, scales=(2,))
    assert abs(cap1["2"]["edge_capture"] - 1.0) < 1e-12
    assert abs(cap2["2"]["edge_capture"] - 0.25) < 1e-12
    nested = nested_edge_metrics(
        {"L1": cap1, "L2": cap2, "L3": cap2},
        {"L1": pair_fraction(l1), "L2": pair_fraction(l2), "L3": pair_fraction(l2)},
        scales=(2,),
    )
    assert abs(nested["2"]["L1_to_L2"]["edge_retention"] - 0.25) < 1e-12
    assert abs(nested["2"]["L1_to_L2"]["pair_retention"] - 1.0 / 3.0) < 1e-12
    assert abs(nested["2"]["L1_to_L2"]["lift"] - 0.75) < 1e-12
    # Exact reference mode geometry: two duplicated orthogonal directions.
    rows = np.array(
        [[1, 0], [1, 0], [0, 1], [0, 1]], dtype=np.float64
    )
    rows = rows / np.linalg.norm(rows, axis=1, keepdims=True)
    x = sparse.csr_matrix(rows)
    geom = reference_mode_geometry(x, {"L1": l1, "L2": l2, "L3": l2})
    assert abs(geom["means"]["within_L2"] - 1.0) < 1e-12
    assert geom["means"]["across_L1"] is None
    assert abs(geom["separation"]["L2_within_minus_siblings"] - 1.0) < 1e-12
    ref_labels, ref_stats = reference_mutual_partition(
        np.array([[1, 2], [0, 2], [0, 1], [0, 1]], dtype=np.int64), 2
    )
    assert ref_labels.shape == (4,)
    assert ref_stats["n_items"] == 4


def build_reference(root: Path) -> dict:
    valid_path = root / "results" / "stage0_build_parquet_2018" / "valid.parquet"
    table = pq.read_table(valid_path)
    histories = table["history"].to_pylist()
    next_targets = table["target"].to_pylist()
    return {
        "valid_path": valid_path,
        "histories": histories,
        "next_targets": next_targets,
        "valid_rows": len(histories),
    }


def build_normalized_reference(
    root: Path, n_items: int, histories: list, next_targets: list
) -> tuple[sparse.csr_matrix, dict]:
    rows: list[int] = []
    cols: list[int] = []
    unique_anchors: set[int] = set()
    unique_nexts: set[int] = set()
    transition_pairs = 0
    for history, target in zip(histories, next_targets):
        if not history:
            continue
        seq = [int(x) for x in history]
        for left, right in zip(seq, seq[1:]):
            if left != right:
                rows.append(left)
                cols.append(right)
                unique_anchors.add(left)
                unique_nexts.add(right)
                transition_pairs += 1
        left, right = seq[-1], int(target)
        if left != right:
            rows.append(left)
            cols.append(right)
            unique_anchors.add(left)
            unique_nexts.add(right)
            transition_pairs += 1
    counts = sparse.coo_matrix(
        (
            np.ones(len(rows), dtype=np.float32),
            (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)),
        ),
        shape=(n_items, n_items),
    ).tocsr()
    counts.sum_duplicates()
    document_frequency = np.asarray((counts > 0).sum(axis=0)).ravel().astype(np.float64)
    idf = np.log((1.0 + n_items) / (1.0 + document_frequency)) + 1.0
    weighted = (counts.astype(np.float64) @ sparse.diags(idf)).tocsr()
    row_sq = np.asarray(weighted.multiply(weighted).sum(axis=1)).ravel()
    row_norm = np.sqrt(row_sq)
    supported = row_norm > 0
    normalized = sparse.diags(
        np.where(supported, 1.0 / np.maximum(row_norm, 1e-30), 0.0)
    ) @ weighted
    return normalized.tocsr(), {
        "transition_pairs": int(transition_pairs),
        "unique_anchors": int(len(unique_anchors)),
        "unique_next_items": int(len(unique_nexts)),
        "reference_supported_items": int(supported.sum()),
        "reference_weighting": "row-normalized sublinear IDF-weighted transition counts; cosine neighbor ranking excluding self",
        "reference_scales": list(SCALES),
    }


def load_candidate(root: Path, key: str) -> dict:
    meta = CANDIDATES[key]
    result_path = HERE / meta["result"]
    result = json.loads(result_path.read_text())
    sid_path = Path(result["stage2_provenance"]["result_item_sids"])
    sid = json.loads(sid_path.read_text())
    stats_path = HERE / meta["stats"]
    target_stats = json.loads(stats_path.read_text())
    target_path = target_stats.get("target_path")
    if target_path:
        tp = root / target_path if not Path(target_path).is_absolute() else Path(target_path)
    else:
        candidate_npzs = sorted(HERE.glob(f"motifgraphsid_target_{key}*.npz"))
        if not candidate_npzs:
            raise FileNotFoundError(f"target npz not found for {key}")
        tp = candidate_npzs[-1]
    target_npz = np.load(tp, allow_pickle=True)
    target_valid = np.asarray(target_npz["valid"], dtype=bool).reshape(-1)
    metrics_path = root / result["stage2_provenance"]["stage2_metrics_record"]
    stage2_metrics = json.loads(metrics_path.read_text())
    stage3_run = result["stage3_run"]
    return {
        "arm": meta["arm"],
        "sid_path": sid_path,
        "sid_sha256": sha256_file(sid_path),
        "sid": sid,
        "result_path": result_path,
        "result": result,
        "target_path": tp,
        "target_valid": target_valid,
        "stage2_metrics_path": metrics_path,
        "stage2_metrics": stage2_metrics,
        "stage3_metrics": stage3_run["metrics"],
        "stage3_layer_hits": stage3_run.get("layer_hits", {}),
        "stage3_wall_time_s": stage3_run.get("wall_time_s"),
    }


def main() -> None:
    root = V46.repo_root()
    self_test()
    reference = build_reference(root)
    candidates_loaded = {key: load_candidate(root, key) for key in CANDIDATES}
    all_sids = list(candidates_loaded.values())
    n_items = max(int(k) for sid in (c["sid"] for c in all_sids) for k in sid) + 1
    all_valid = np.ones(n_items, dtype=bool)
    for cand in all_sids:
        valid = cand["target_valid"]
        if valid.shape[0] != n_items:
            raise ValueError("target valid length mismatch")
        all_valid &= valid.astype(bool)
    normalized, ref_stats = build_normalized_reference(
        root, n_items, reference["histories"], reference["next_targets"]
    )
    supported = np.asarray(normalized.getnnz(axis=1) > 0)
    common_mask = supported & all_valid
    common_indices = np.flatnonzero(common_mask).astype(np.int64)
    n_common = int(common_indices.size)
    if n_common == 0:
        raise ValueError("no common reference-supported items")
    normalized_common = normalized[common_indices].tocsr()
    ref_top, ref_top_sim = V46.sparse_topk_neighbors(normalized_common, MAX_K)

    ref_partitions = {}
    ref_partition_stats = {}
    for k in SCALES:
        labels, stats = reference_mutual_partition(ref_top, k)
        ref_partitions[str(k)] = labels
        ref_partition_stats[str(k)] = stats

    candidate_outputs = {}
    summary = {}
    predictor_values = {}
    for key, cand in candidates_loaded.items():
        sid = cand["sid"]
        level_labels = {
            f"L{lvl}": factorize_prefix_sid(common_indices, sid, lvl)
            for lvl in (1, 2, 3)
        }
        partition_stats = {lvl: partition_counts(labels) for lvl, labels in level_labels.items()}
        captures = {
            lvl: reference_edge_capture(labels, ref_top, SCALES)
            for lvl, labels in level_labels.items()
        }
        pair_frac = {lvl: partition_stats[lvl]["pair_fraction"] for lvl in LEVELS}
        enrichment = {}
        for lvl in LEVELS:
            enrichment[lvl] = {}
            for k in SCALES:
                kk = str(k)
                cap = captures[lvl][kk]["edge_capture"]
                pf = pair_frac[lvl]
                enrichment[lvl][kk] = {
                    "enrichment_ratio": float(cap / pf) if pf > 1e-15 else None,
                    "mode_excess_capture": float(cap - pf),
                }
        nested = nested_edge_metrics(captures, pair_frac, SCALES)
        nmi_ari = {}
        for k in SCALES:
            kk = str(k)
            nmi_ari[kk] = {}
            for lvl in LEVELS:
                p = contingency_metrics(level_labels[lvl], ref_partitions[kk])
                nmi_ari[kk][lvl] = {"nmi": p["nmi"], "ari": p["ari"]}
        mode_geom = reference_mode_geometry(normalized_common, level_labels)
        # Cross-candidate SID partition agreement at each level.
        output = {
            "arm": cand["arm"],
            "sid_path": str(cand["sid_path"]),
            "sid_sha256": cand["sid_sha256"],
            "result_json": str(cand["result_path"].relative_to(root)),
            "result_json_sha256": sha256_file(cand["result_path"]),
            "target_path": str(cand["target_path"].relative_to(root))
            if Path(cand["target_path"]).is_relative_to(root)
            else str(cand["target_path"]),
            "partition_stats": partition_stats,
            "reference_edge_capture": captures,
            "reference_enrichment": enrichment,
            "nested_refinement": nested,
            "nmi_ari_vs_reference_mutual_components": nmi_ari,
            "reference_mode_separation": mode_geom,
            "stage2": {
                "path": str(cand["stage2_metrics_path"].relative_to(root)),
                "sha256": sha256_file(cand["stage2_metrics_path"]),
                "l1_collision": cand["stage2_metrics"]["l1_collision"],
                "l2_collision": cand["stage2_metrics"]["l2_collision"],
                "l3_collision": cand["stage2_metrics"]["l3_collision"],
                "l1_distinct": cand["stage2_metrics"]["l1_distinct"],
                "l1_positive_hit_rate": cand["stage2_metrics"]["l1_positive_hit_rate"],
                "l3_refinement_gain_bits": cand["stage2_metrics"]["l3_refinement_gain_bits"],
                "audit_loss": cand["stage2_metrics"]["stage2_dynamics"]["audit_loss"],
            },
            "stage3": {
                "metrics": cand["stage3_metrics"],
                "layer_hits": cand["stage3_layer_hits"],
                "wall_time_s": cand["stage3_wall_time_s"],
            },
        }
        candidate_outputs[key] = output
        row = {
            "arm": cand["arm"],
            "sid_L1_groups": partition_stats["L1"]["n_groups"],
            "sid_L2_groups": partition_stats["L2"]["n_groups"],
            "sid_L3_groups": partition_stats["L3"]["n_groups"],
            "L1_pair_fraction": partition_stats["L1"]["pair_fraction"],
            "L2_pair_fraction": partition_stats["L2"]["pair_fraction"],
            "L3_pair_fraction": partition_stats["L3"]["pair_fraction"],
            "L1_edge_capture@10": captures["L1"]["10"]["edge_capture"],
            "L2_edge_capture@10": captures["L2"]["10"]["edge_capture"],
            "L3_edge_capture@10": captures["L3"]["10"]["edge_capture"],
            "L1_edge_capture@100": captures["L1"]["100"]["edge_capture"],
            "L2_edge_capture@100": captures["L2"]["100"]["edge_capture"],
            "L3_edge_capture@100": captures["L3"]["100"]["edge_capture"],
            "L1_enrichment@10": enrichment["L1"]["10"]["enrichment_ratio"],
            "L2_enrichment@10": enrichment["L2"]["10"]["enrichment_ratio"],
            "L3_enrichment@10": enrichment["L3"]["10"]["enrichment_ratio"],
            "L1_enrichment@100": enrichment["L1"]["100"]["enrichment_ratio"],
            "L2_enrichment@100": enrichment["L2"]["100"]["enrichment_ratio"],
            "L3_enrichment@100": enrichment["L3"]["100"]["enrichment_ratio"],
            "L1_to_L2_nested_lift@10": nested["10"]["L1_to_L2"]["lift"],
            "L2_to_L3_nested_lift@10": nested["10"]["L2_to_L3"]["lift"],
            "L1_to_L2_nested_lift@100": nested["100"]["L1_to_L2"]["lift"],
            "L2_to_L3_nested_lift@100": nested["100"]["L2_to_L3"]["lift"],
            "L1_NMI@10": nmi_ari["10"]["L1"]["nmi"],
            "L2_NMI@10": nmi_ari["10"]["L2"]["nmi"],
            "L3_NMI@10": nmi_ari["10"]["L3"]["nmi"],
            "L1_ARI@10": nmi_ari["10"]["L1"]["ari"],
            "L2_ARI@10": nmi_ari["10"]["L2"]["ari"],
            "L3_ARI@10": nmi_ari["10"]["L3"]["ari"],
            "L1_within_ref_cos": mode_geom["levels"]["L1"]["within_mean_reference_cosine"],
            "L2_within_ref_cos": mode_geom["levels"]["L2"]["within_mean_reference_cosine"],
            "L3_within_ref_cos": mode_geom["levels"]["L3"]["within_mean_reference_cosine"],
            "L1_within_minus_across": mode_geom["separation"]["L1_within_minus_across_L1"],
            "L2_within_minus_siblings": mode_geom["separation"]["L2_within_minus_siblings"],
            "L3_within_minus_siblings": mode_geom["separation"]["L3_within_minus_siblings"],
            "stage2_l3_collision": cand["stage2_metrics"]["l3_collision"],
            "stage2_l1_positive_hit_rate": cand["stage2_metrics"]["l1_positive_hit_rate"],
            "stage2_audit_loss": cand["stage2_metrics"]["stage2_dynamics"]["audit_loss"],
            "stage3_R@5": cand["stage3_metrics"].get("test_R@5"),
            "stage3_R@10": cand["stage3_metrics"].get("test_R@10"),
            "stage3_NDCG@5": cand["stage3_metrics"].get("test_NDCG@5"),
            "stage3_NDCG@10": cand["stage3_metrics"].get("test_NDCG@10"),
            "stage3_L1_hits": cand["stage3_layer_hits"].get("L1"),
            "stage3_L2_hits": cand["stage3_layer_hits"].get("L2"),
            "stage3_L3_hits": cand["stage3_layer_hits"].get("L3"),
        }
        summary[key] = row
        predictor_values[key] = row

    # SID hierarchy dominant-nesting / branch profile summary across levels.
    branch_profile = {}
    for key, out in candidate_outputs.items():
        ps = out["partition_stats"]
        branch_profile[key] = {
            "L2_per_L1_groups": float(ps["L2"]["n_groups"] / ps["L1"]["n_groups"]),
            "L3_per_L2_groups": float(ps["L3"]["n_groups"] / ps["L2"]["n_groups"]),
            "L1_largest_fraction": ps["L1"]["largest_fraction"],
            "L2_largest_fraction": ps["L2"]["largest_fraction"],
            "L3_largest_fraction": ps["L3"]["largest_fraction"],
            "pair_fraction_ratio_L2_over_L1": ps["L2"]["pair_fraction"] / ps["L1"]["pair_fraction"],
            "pair_fraction_ratio_L3_over_L2": ps["L3"]["pair_fraction"] / ps["L2"]["pair_fraction"],
        }

    # Exploratory Stage2/Stage3 coupling across the six candidates.
    target_names = {
        "stage3_R@10": "stage3_R@10",
        "stage3_R@5": "stage3_R@5",
        "stage3_NDCG@10": "stage3_NDCG@10",
        "stage3_NDCG@5": "stage3_NDCG@5",
        "stage2_l3_collision": "stage2_l3_collision",
        "stage2_l1_positive_hit_rate": "stage2_l1_positive_hit_rate",
    }
    predictor_names = [
        k for k, v in summary["v41"].items() if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    coupling = {"n_candidates": len(CANDIDATES), "observational_only": True, "spearman_rho": {}}
    for tname, tkey in target_names.items():
        coupling["spearman_rho"][tname] = {}
        for pname in predictor_names:
            pairs = [
                (summary[k].get(pname), summary[k].get(tkey))
                for k in CANDIDATES
                if summary[k].get(pname) is not None and summary[k].get(tkey) is not None
            ]
            if len(pairs) < 3:
                coupling["spearman_rho"][tname][pname] = None
                continue
            x = np.asarray([p[0] for p in pairs], dtype=np.float64)
            y = np.asarray([p[1] for p in pairs], dtype=np.float64)
            if x.std() <= 1e-12 or y.std() <= 1e-12:
                coupling["spearman_rho"][tname][pname] = None
            else:
                coupling["spearman_rho"][tname][pname] = {
                    "rho": float(spearmanr(x, y).statistic),
                    "n": len(pairs),
                }

    output = {
        "schema": "genrec.motifgraphsid.v49_diagnostic_sid_reference_hierarchy/1",
        "scope": "diagnostic-only (no formal Stage2/Stage3 training)",
        "candidates": list(CANDIDATES),
        "independence_and_leakage_boundary": {
            "reference_source": "results/stage0_build_parquet_2018/valid.parquet",
            "valid_parquet_sha256": sha256_file(reference["valid_path"]),
            "test_parquet_used": False,
            "training_fusion_events_used_for_reference": False,
            "validation_rows": int(reference["valid_rows"]),
            **ref_stats,
            "common_valid_supported_items": n_common,
            "common_item_ids_first_last": [int(common_indices[0]), int(common_indices[-1])],
            "sample_queries": 0,
        },
        "reference_mutual_component_partitions": ref_partition_stats,
        "candidate_summary": summary,
        "candidates_detail": candidate_outputs,
        "hierarchy_branch_profile": branch_profile,
        "stage2_stage3_coupling": coupling,
        "definitions": {
            "reference_graph": "Independent validation next-item transition counts (consecutive history pairs plus history[-1]->target), IDF weighted and row L2 normalized over 9922 items; cosine top-100 neighbors computed within common supported items, self excluded.",
            "edge_capture": "Mean over common items of fraction of directed reference top-k neighbors sharing the same SID prefix level l; P(same prefix_l | reference top-k edge).",
            "pair_fraction": "P(same SID prefix level l) for a uniformly random ordered distinct item pair across the common item set.",
            "enrichment_ratio": "edge_capture / pair_fraction; 1.0 means SID prefix co-membership independent of reference top-k edges.",
            "mode_excess_capture": "edge_capture - pair_fraction (excess reference-neighbor co-membership over random pairs).",
            "nested_refinement_lift": "For coarse->fine SID levels, (edge_capture_fine / edge_capture_coarse) / (pair_fraction_fine / pair_fraction_coarse); >1 means reference edges are preferentially retained when refining the SID hierarchy.",
            "reference_mutual_components": "Connected components of reciprocal top-k reference neighbor graph at each scale k; used as a reference partition for NMI/ARI (observational, graph components are not guaranteed to be balanced).",
            "reference_mode_separation": "Exact unordered/ordered reference cosine pair means computed from group row sums for within-SID-prefix pairs vs same-parent-different-child sibling pairs vs across-L1 pairs; no sampling.",
        },
    }
    out_path = HERE / "V49_DIAGNOSTIC_SID_REFERENCE_HIERARCHY.json"
    out_path.write_text(
        json.dumps(to_py(output), indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(out_path.relative_to(root)), "n_common": n_common}, indent=2))
    for key in CANDIDATES:
        r = summary[key]
        print(
            key,
            "L1/L2/L3 edge@10",
            f"{r['L1_edge_capture@10']:.4f}/{r['L2_edge_capture@10']:.4f}/{r['L3_edge_capture@10']:.4f}",
            "enrich@10",
            f"{r['L1_enrichment@10']:.3f}/{r['L2_enrichment@10']:.3f}/{r['L3_enrichment@10']:.3f}",
            "lift L2/L3@10",
            f"{r['L1_to_L2_nested_lift@10']:.3f}/{r['L2_to_L3_nested_lift@10']:.3f}",
            "NMI@10 L1/L2/L3",
            f"{r['L1_NMI@10']:.3f}/{r['L2_NMI@10']:.3f}/{r['L3_NMI@10']:.3f}",
            "mode_gap L1/L2/L3",
            f"{r['L1_within_minus_across']:.5f}/{r['L2_within_minus_siblings']:.5f}/{r['L3_within_minus_siblings']:.5f}",
            f"R10={r['stage3_R@10']:.5f}",
        )


if __name__ == "__main__":
    main()
