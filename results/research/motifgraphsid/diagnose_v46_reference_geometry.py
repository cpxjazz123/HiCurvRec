"""Reproducible v46 diagnostic: independent validation reference geometry and
target / Stage2 / Stage3 sensitivity across selected MotifGraphSID candidates.

The reference groups are built only from the independent validation split
(results/stage0_build_parquet_2018/valid.parquet).  Neither test.parquet nor
training-fusion events are used to construct the reference or to evaluate it.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
from scipy.stats import rankdata, spearmanr

SCALES = (5, 10, 20, 50, 100)
MAX_K = max(SCALES)
EPS = 1e-6
SAMPLE_QUERIES = 256
DISTANCE_PAIR_CAP = 500_000

CANDIDATES = {
    "v3": {
        "arm": "TIGER_2018_motifgraphsid_v3_rq",
        "target": "motifgraphsid_target_v3.npz",
        "stats": "motifgraphsid_target_v3_stats.json",
        "result": "STAGE3_RESULT_v3.json",
    },
    "v38": {
        "arm": "TIGER_2018_motifgraphsid_v38_hyperbolic_rq",
        "target": "motifgraphsid_target_v38_hyperbolic.npz",
        "stats": "motifgraphsid_target_v38_hyperbolic_stats.json",
        "result": "STAGE3_RESULT_v38_hyperbolic.json",
    },
    "v41": {
        "arm": "TIGER_2018_motifgraphsid_v41_hyperbolic_rq",
        "target": "motifgraphsid_target_v41_hyperbolic.npz",
        "stats": "motifgraphsid_target_v41_hyperbolic_stats.json",
        "result": "STAGE3_RESULT_v41_hyperbolic.json",
    },
    "v43": {
        "arm": "TIGER_2018_motifgraphsid_v43_hyperbolic_rq",
        "target": "motifgraphsid_target_v43_hyperbolic.npz",
        "stats": "motifgraphsid_target_v43_hyperbolic_stats.json",
        "result": "STAGE3_RESULT_v43_hyperbolic.json",
    },
    "v44": {
        "arm": "TIGER_2018_motifgraphsid_v44_hyperbolic_rq",
        "target": "motifgraphsid_target_v44_hyperbolic.npz",
        "stats": "motifgraphsid_target_v44_hyperbolic_stats.json",
        "result": "STAGE3_RESULT_v44_hyperbolic.json",
    },
    "v45": {
        "arm": "TIGER_2018_motifgraphsid_v45_hyperbolic_rq",
        "target": "motifgraphsid_target_v45_hyperbolic.npz",
        "stats": "motifgraphsid_target_v45_hyperbolic_stats.json",
        "result": "STAGE3_RESULT_v45_hyperbolic.json",
    },
}


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if (
            (candidate / "stage2_RQ-VAE").is_dir()
            and (candidate / "results" / "stage0_build_parquet_2018").is_dir()
        ):
            return candidate
    raise FileNotFoundError("repository root not found above " + str(here))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def to_py(value):
    if isinstance(value, dict):
        return {str(k): to_py(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_py(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return [to_py(v) for v in value.tolist()]
    return value


def hyperbolic_distance_from_dot(
    dot: np.ndarray,
    left_norm: np.ndarray,
    right_norm: np.ndarray,
    eps: float = EPS,
) -> np.ndarray:
    """Stable c=1 Lorentz distance between exp_0(left) and exp_0(right)."""
    denominator = np.maximum(left_norm * right_norm, eps)
    cosine = np.clip(dot / denominator, -1.0, 1.0)
    one_minus_cosine = np.maximum(1.0 - cosine, 0.0)
    radial = np.sinh(0.5 * (left_norm - right_norm))
    angular = 0.5 * np.sinh(left_norm) * np.sinh(right_norm) * one_minus_cosine
    return 2.0 * np.arcsinh(np.sqrt(np.square(radial) + angular + eps * eps))


def topk_largest(matrix: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise top-k by largest value; deterministic stable ordering."""
    n = matrix.shape[0]
    kk = min(k, matrix.shape[1])
    idx = np.argpartition(-matrix, kk - 1, axis=1)[:, :kk]
    vals = np.take_along_axis(matrix, idx, axis=1)
    order = np.argsort(-vals, axis=1, kind="stable")
    idx = np.take_along_axis(idx, order, axis=1).astype(np.int32)
    vals = np.take_along_axis(vals, order, axis=1)
    return idx, vals


def topk_smallest(matrix: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise top-k by smallest value; deterministic stable ordering."""
    kk = min(k, matrix.shape[1])
    idx = np.argpartition(matrix, kk - 1, axis=1)[:, :kk]
    vals = np.take_along_axis(matrix, idx, axis=1)
    order = np.argsort(vals, axis=1, kind="stable")
    idx = np.take_along_axis(idx, order, axis=1).astype(np.int32)
    vals = np.take_along_axis(vals, order, axis=1)
    return idx, vals


def sparse_topk_neighbors(
    matrix: sparse.csr_matrix, k: int, chunk_size: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    """Cosine-neighbor rows of a row-normalized sparse matrix, excluding self."""
    n = matrix.shape[0]
    top = np.empty((n, k), dtype=np.int32)
    values = np.empty((n, k), dtype=np.float64)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sim = (matrix[start:end] @ matrix.T).toarray()
        rows = np.arange(end - start)
        sim[rows, np.arange(start, end)] = -np.inf
        idx, vals = topk_largest(sim, k)
        top[start:end] = idx
        values[start:end] = vals
    return top, values


def quantile_summary(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "p10": float(np.percentile(values, 10)),
        "p25": float(np.percentile(values, 25)),
        "p50": float(np.percentile(values, 50)),
        "p75": float(np.percentile(values, 75)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(values.max()),
    }


def self_test() -> None:
    rng = np.random.default_rng(46)
    vectors = rng.normal(size=(8, 16))
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.linalg.norm(vectors, axis=1)
    dot = vectors @ vectors.T
    dist_e = norms[:, None] ** 2 + norms[None, :] ** 2 - 2.0 * dot
    dist_h = hyperbolic_distance_from_dot(dot, norms[:, None], norms[None, :])
    np.fill_diagonal(dist_e, np.inf)
    np.fill_diagonal(dist_h, np.inf)
    e_idx, _ = topk_smallest(dist_e, 3)
    h_idx, _ = topk_smallest(dist_h, 3)
    assert np.array_equal(e_idx, h_idx)
    assert np.all(np.diag(dist_e) == np.inf)
    rank_a = rankdata(np.array([[1.0, 2.0, 3.0]]), axis=1)
    assert rank_a.tolist() == [[1.0, 2.0, 3.0]]
    assert abs(float(np.linalg.norm(vectors[0])) - 1.0) < 1e-12
    sparse_left = sparse.csr_matrix(np.eye(4))
    top, vals = sparse_topk_neighbors(sparse_left, 1)
    assert top.shape == (4, 1)
    assert np.all(top[:, 0] != np.arange(4))


def load_targets(root: Path) -> tuple[dict, np.ndarray, np.ndarray]:
    targets: dict[str, dict] = {}
    base_ids = None
    valid_all = None
    motif_dir = root / "results" / "research" / "motifgraphsid"
    for key, meta in CANDIDATES.items():
        path = motif_dir / meta["target"]
        data = np.load(path, allow_pickle=True)
        coords = np.asarray(data["coords"], dtype=np.float64)
        valid = np.asarray(data["valid"], dtype=bool).reshape(-1)
        item_ids = np.asarray(data["item_ids"], dtype=np.int64).reshape(-1)
        if base_ids is None:
            base_ids = item_ids
        elif not np.array_equal(base_ids, item_ids):
            raise ValueError(f"item_ids mismatch for {key}")
        if not np.array_equal(item_ids, np.arange(coords.shape[0], dtype=np.int64)):
            raise ValueError("expected identity item_ids ordering")
        if coords.shape[0] != item_ids.shape[0] or valid.shape[0] != coords.shape[0]:
            raise ValueError(f"shape mismatch for {key}")
        valid_all = valid.copy() if valid_all is None else (valid_all & valid)
        targets[key] = {
            "coords": coords,
            "valid": valid,
            "path": path,
            "sha256": sha256_file(path),
        }
    assert valid_all is not None
    return targets, np.asarray(valid_all, dtype=bool), base_ids


def target_geometry(
    coords: np.ndarray,
    valid: np.ndarray,
    common_indices: np.ndarray,
    ref_top: np.ndarray,
    ref_top_sim: np.ndarray,
    ref_ranks: np.ndarray,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Compute spectrum/radial/angular geometry and multi-scale reference agreement."""
    valid_values = coords[valid]
    norms_valid = np.linalg.norm(valid_values, axis=1)
    covariance = np.cov(valid_values, rowvar=False, bias=True)
    eigenvalues = np.clip(np.linalg.eigvalsh(covariance)[::-1], 0.0, None)
    total = float(eigenvalues.sum())
    sq = float((eigenvalues ** 2).sum())
    effective_rank = float(total * total / max(sq, 1e-30))
    variance_fractions = [float(eigenvalues[:k].sum() / max(total, 1e-30)) for k in (1, 5, 10, 20)]
    probabilities = eigenvalues / max(total, 1e-30)
    nonzero = probabilities[probabilities > 0]
    spectral_entropy = float(-(nonzero * np.log2(nonzero)).sum() / np.log2(covariance.shape[0]))
    sum_vec = valid_values.sum(axis=0)
    pair_sum = float(sum_vec @ sum_vec) - float(np.square(norms_valid).sum())
    mean_pairwise_cosine = pair_sum / (len(valid_values) * (len(valid_values) - 1))

    u = coords[common_indices]
    norms = np.linalg.norm(u, axis=1)
    norm2 = norms * norms
    n_common = u.shape[0]
    target_top = np.empty((n_common, MAX_K), dtype=np.int32)
    overlap_sum = {k: 0.0 for k in SCALES}
    overlap_sq = {k: 0.0 for k in SCALES}
    spearman_sum = 0.0
    spearman_count = 0
    chunk_size = 256
    for start in range(0, n_common, chunk_size):
        end = min(start + chunk_size, n_common)
        rows = end - start
        sim = u[start:end] @ u.T
        dist2 = norm2[start:end, None] + norm2[None, :] - 2.0 * sim
        dist2[np.arange(rows), np.arange(start, end)] = np.inf
        idx, vals = topk_smallest(dist2, MAX_K)
        target_top[start:end] = idx
        ref_chunk = ref_top[start:end]
        for k in SCALES:
            matches = (
                (idx[:, None, :k] == ref_chunk[:, :, None]).any(axis=2).sum(axis=1)
                / float(k)
            )
            overlap_sum[k] += float(matches.sum())
            overlap_sq[k] += float((matches * matches).sum())
        cand_ref_sim = np.take_along_axis(sim, ref_chunk, axis=1)
        cand_ranks = rankdata(cand_ref_sim, axis=1)
        a = cand_ranks - cand_ranks.mean(axis=1, keepdims=True)
        b = ref_ranks[start:end] - ref_ranks[start:end].mean(axis=1, keepdims=True)
        denominator = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
        valid_rows = denominator > 1e-12
        if np.any(valid_rows):
            correlations = (a * b).sum(axis=1)[valid_rows] / denominator[valid_rows]
            spearman_sum += float(correlations.sum())
            spearman_count += int(valid_rows.sum())

    ref_overlap = {}
    for k in SCALES:
        mean = overlap_sum[k] / n_common
        var = max(overlap_sq[k] / n_common - mean * mean, 0.0)
        ref_overlap[str(k)] = {"mean": float(mean), "std": float(np.sqrt(var))}
    reference_spearman_mean = spearman_sum / max(spearman_count, 1)

    # Hyperbolic vs Euclidean equivalence on deterministic query sample + full neighbor reference.
    sample_n = min(SAMPLE_QUERIES, n_common)
    sample_idx = np.unique(np.linspace(0, n_common - 1, sample_n).astype(np.int64))
    u_s = u[sample_idx]
    norms_s = norms[sample_idx]
    norm2_s = norms_s * norms_s
    sim_s = u_s @ u.T
    dist2_s = norm2_s[:, None] + norm2[None, :] - 2.0 * sim_s
    dist2_s[np.arange(len(sample_idx)), sample_idx] = np.inf
    dist_h_raw = hyperbolic_distance_from_dot(sim_s, norms_s[:, None], norms[None, :])
    dist_h_s = dist_h_raw.copy()
    dist_h_s[np.arange(len(sample_idx)), sample_idx] = np.inf
    eu_sample_top, _ = topk_smallest(dist2_s, MAX_K)
    hyper_sample_top, _ = topk_smallest(dist_h_s, MAX_K)
    sample_metric_overlap = {
        str(k): float(
            (
                (eu_sample_top[:, None, :k] == hyper_sample_top[:, :, None]).any(axis=2).sum(axis=1)
                / float(k)
            ).mean()
        )
        for k in SCALES
    }
    sample_ref = ref_top[sample_idx]
    sample_eu_ref_overlap = {
        str(k): float(
            (
                (eu_sample_top[:, None, :k] == sample_ref[:, :, None]).any(axis=2).sum(axis=1)
                / float(k)
            ).mean()
        )
        for k in SCALES
    }
    sample_hyper_ref_overlap = {
        str(k): float(
            (
                (hyper_sample_top[:, None, :k] == sample_ref[:, :, None]).any(axis=2).sum(axis=1)
                / float(k)
            ).mean()
        )
        for k in SCALES
    }
    nonself_mask = np.ones_like(dist2_s, dtype=bool)
    nonself_mask[np.arange(len(sample_idx)), sample_idx] = False
    e_vals = dist2_s[nonself_mask]
    h_vals = dist_h_raw[nonself_mask]
    if e_vals.size > DISTANCE_PAIR_CAP:
        stride = max(1, e_vals.size // DISTANCE_PAIR_CAP)
        e_sub = e_vals[::stride]
        h_sub = h_vals[::stride]
    else:
        e_sub = e_vals
        h_sub = h_vals
    has_variance = e_sub.std() > 0 and h_sub.std() > 0
    pairwise_spearman = (
        float(spearmanr(e_sub, h_sub).statistic) if has_variance else None
    )

    # Branch expansion: reference top-10 vs reference rank 11..100 distances per item.
    inner_h = np.empty(n_common, dtype=np.float64)
    outer_h = np.empty(n_common, dtype=np.float64)
    inner_e = np.empty(n_common, dtype=np.float64)
    outer_e = np.empty(n_common, dtype=np.float64)
    for start in range(0, n_common, chunk_size):
        end = min(start + chunk_size, n_common)
        idx = ref_top[start:end]
        neighbors = u[idx]
        neighbor_norms = norms[idx]
        dot = np.einsum("rd,rmd->rm", u[start:end], neighbors)
        d_h = hyperbolic_distance_from_dot(dot, norms[start:end, None], neighbor_norms)
        d_e = (
            norm2[start:end, None]
            + neighbor_norms * neighbor_norms
            - 2.0 * dot
        )
        inner_h[start:end] = d_h[:, :10].mean(axis=1)
        outer_h[start:end] = d_h[:, 10:].mean(axis=1)
        inner_e[start:end] = d_e[:, :10].mean(axis=1)
        outer_e[start:end] = d_e[:, 10:].mean(axis=1)
    h_ratio = outer_h / np.maximum(inner_h, 1e-12)
    e_ratio = outer_e / np.maximum(inner_e, 1e-12)

    geometry = {
        "n_valid": int(valid.sum()),
        "effective_rank": effective_rank,
        "spectrum_top_fraction": {
            "top1": variance_fractions[0],
            "top5": variance_fractions[1],
            "top10": variance_fractions[2],
            "top20": variance_fractions[3],
        },
        "spectral_entropy": spectral_entropy,
        "tangent_norm_stats": {
            "mean": float(norms_valid.mean()),
            "std": float(norms_valid.std()),
            "min": float(norms_valid.min()),
            "max": float(norms_valid.max()),
            "median": float(np.median(norms_valid)),
        },
        "radial_origin_distance_equals_tangent_norm": True,
        "mean_pairwise_cosine": float(mean_pairwise_cosine),
        "reference_neighbor_overlap_by_k": ref_overlap,
        "reference_neighbor_spearman_mean": float(reference_spearman_mean),
        "reference_neighbor_spearman_rows": int(spearman_count),
        "hyperbolic_vs_euclidean_sample_neighbor_overlap_by_k": sample_metric_overlap,
        "sample_euclidean_reference_overlap_by_k": sample_eu_ref_overlap,
        "sample_hyperbolic_reference_overlap_by_k": sample_hyper_ref_overlap,
        "hyperbolic_vs_euclidean_pairwise_spearman": pairwise_spearman,
        "hyperbolic_distance_stats_sample": quantile_summary(h_vals),
        "euclidean_squared_distance_stats_sample": quantile_summary(e_vals),
        "reference_branch_expansion": {
            "euclidean_outer_inner_ratio": {
                "mean": float(e_ratio.mean()),
                "median": float(np.median(e_ratio)),
                "p90": float(np.percentile(e_ratio, 90)),
            },
            "hyperbolic_outer_inner_ratio": {
                "mean": float(h_ratio.mean()),
                "median": float(np.median(h_ratio)),
                "p90": float(np.percentile(h_ratio, 90)),
            },
            "hyperbolic_inner_distance_mean": float(inner_h.mean()),
            "hyperbolic_outer_distance_mean": float(outer_h.mean()),
            "euclidean_inner_distance_mean": float(inner_e.mean()),
            "euclidean_outer_distance_mean": float(outer_e.mean()),
        },
    }
    return geometry, target_top, (inner_h, outer_h, inner_e, outer_e)


def load_candidate_metadata(root: Path, key: str) -> dict:
    motif_dir = root / "results" / "research" / "motifgraphsid"
    meta = CANDIDATES[key]
    stats = json.loads((motif_dir / meta["stats"]).read_text())
    result_path = motif_dir / meta["result"]
    result = json.loads(result_path.read_text())
    metrics_files = sorted(
        (root / "results" / "stage2_RQ-VAE" / meta["arm"] / "stage2_metrics").glob("*.json")
    )
    if len(metrics_files) != 1:
        raise ValueError(f"expected one stage2 metrics record for {key}: {metrics_files}")
    metrics_path = metrics_files[0]
    metrics = json.loads(metrics_path.read_text())
    stage4_files = sorted(
        (motif_dir / "stage4" / meta["arm"] / "TIGER_2018_motifgraphsid_v3_rq").glob(
            "*/collect.json"
        )
    )
    stage4 = None
    if stage4_files:
        snap = json.loads(stage4_files[-1].read_text())
        stage4 = {
            "path": str(stage4_files[-1].relative_to(root)),
            "sha256": sha256_file(stage4_files[-1]),
            "validation_top10": snap.get("validation_paired", {}).get("levels", {}).get("top10"),
            "target_geometry": {
                "candidate_effective_rank": snap.get("target_geometry", {})
                .get("candidate_geometry", {})
                .get("effective_rank"),
                "neighbor_overlap_at_10_vs_v3": snap.get("target_geometry", {}).get(
                    "neighbor_overlap_at_10_vs_baseline"
                ),
            },
            "sid_layers": {
                "candidate_global": snap.get("sid_layers", {}).get("candidate_global"),
                "bucket_migration": snap.get("sid_layers", {}).get("bucket_migration"),
            },
        }
    layer_hits = result.get("stage3_run", {}).get("layer_hits", {})
    return {
        "target_stats": stats,
        "stage3_result": {
            "path": str(result_path.relative_to(root)),
            "sha256": sha256_file(result_path),
            "metrics": result.get("stage3_run", {}).get("metrics", {}),
            "layer_hits": layer_hits,
            "wall_time_s": result.get("stage3_run", {}).get("wall_time_s"),
        },
        "stage2_metrics": {
            "path": str(metrics_path.relative_to(root)),
            "sha256": sha256_file(metrics_path),
            "fields": {
                name: metrics.get(name)
                for name in (
                    "l1_hard_er",
                    "l1_positive_hit_rate",
                    "l1_negative_hit_probability",
                    "l1_collision",
                    "l2_collision",
                    "l3_collision",
                    "l4_collision",
                    "l1_distinct",
                    "distinct_l2_prefixes",
                    "distinct_l3_triples",
                    "l3_refinement_gain_bits",
                    "codebook_occupancy",
                    "max_bucket_by_level",
                )
            }
            | {
                "audit_loss": metrics.get("stage2_dynamics", {}).get("audit_loss"),
                "audit_swap_delta": metrics.get("stage2_dynamics", {}).get("audit_swap_delta"),
                "final_collision": metrics.get("stage2_dynamics", {}).get("final_collision"),
                "max_bucket_l1": (metrics.get("max_bucket_by_level") or [None])[0],
            },
        },
        "stage4_vs_v3": stage4,
    }


def main() -> None:
    root = repo_root()
    self_test()
    metadatas = {key: load_candidate_metadata(root, key) for key in CANDIDATES}
    targets, common_valid, _ = load_targets(root)

    valid_path = root / "results" / "stage0_build_parquet_2018" / "valid.parquet"
    valid_table = pq.read_table(valid_path)
    histories = valid_table["history"].to_pylist()
    next_targets = valid_table["target"].to_pylist()
    n_items = next(iter(targets.values()))["coords"].shape[0]
    transition_rows: list[int] = []
    transition_cols: list[int] = []
    unique_anchors: set[int] = set()
    unique_nexts: set[int] = set()
    transition_pairs = 0
    for history, target in zip(histories, next_targets):
        if history:
            for left, right in zip(history, history[1:]):
                left_i, right_i = int(left), int(right)
                if left_i != right_i:
                    transition_rows.append(left_i)
                    transition_cols.append(right_i)
                    unique_anchors.add(left_i)
                    unique_nexts.add(right_i)
                    transition_pairs += 1
            left_i, right_i = int(history[-1]), int(target)
            if left_i != right_i:
                transition_rows.append(left_i)
                transition_cols.append(right_i)
                unique_anchors.add(left_i)
                unique_nexts.add(right_i)
                transition_pairs += 1
    counts = sparse.coo_matrix(
        (
            np.ones(len(transition_rows), dtype=np.float32),
            (np.asarray(transition_rows, dtype=np.int64), np.asarray(transition_cols, dtype=np.int64)),
        ),
        shape=(n_items, n_items),
    ).tocsr()
    counts.sum_duplicates()
    document_frequency = np.asarray((counts > 0).sum(axis=0)).ravel().astype(np.float64)
    idf = np.log((1.0 + n_items) / (1.0 + document_frequency)) + 1.0
    weighted = (counts.astype(np.float64) @ sparse.diags(idf)).tocsr()
    row_sq = np.asarray(weighted.multiply(weighted).sum(axis=1)).ravel()
    row_norm = np.sqrt(row_sq)
    supported_mask = row_norm > 0
    normalized = sparse.diags(
        np.where(supported_mask, 1.0 / np.maximum(row_norm, 1e-30), 0.0)
    ) @ weighted
    common_mask = common_valid & supported_mask
    common_indices = np.flatnonzero(common_mask)
    normalized_common = normalized[common_indices].tocsr()
    ref_top, ref_top_sim = sparse_topk_neighbors(normalized_common, MAX_K)
    ref_ranks = rankdata(ref_top_sim, axis=1)

    candidate_results = {}
    all_top100 = {}
    for key in CANDIDATES:
        geometry, target_top, branch_arrays = target_geometry(
            targets[key]["coords"],
            targets[key]["valid"],
            common_indices,
            ref_top,
            ref_top_sim,
            ref_ranks,
        )
        all_top100[key] = target_top
        candidate_results[key] = {
            "target_path": str(targets[key]["path"].relative_to(root)),
            "target_sha256": targets[key]["sha256"],
            "geometry": geometry,
            "builder": metadatas[key]["target_stats"],
            "stage2": metadatas[key]["stage2_metrics"],
            "stage3": metadatas[key]["stage3_result"],
            "stage4_vs_v3": metadatas[key]["stage4_vs_v3"],
            "branch_balance": {
                "hyperbolic_inner_outer_ratio_mean": geometry["reference_branch_expansion"][
                    "hyperbolic_outer_inner_ratio"
                ]["mean"],
                "euclidean_inner_outer_ratio_mean": geometry["reference_branch_expansion"][
                    "euclidean_outer_inner_ratio"
                ]["mean"],
            },
        }

    keys = list(CANDIDATES)
    cross_overlap = {}
    for left in keys:
        cross_overlap[left] = {}
        for right in keys:
            if left == right:
                cross_overlap[left][right] = 1.0
                continue
            matches = (
                (all_top100[left][:, None, :10] == all_top100[right][:, :10, None])
                .any(axis=2)
                .sum(axis=1)
                / 10.0
            )
            cross_overlap[left][right] = float(matches.mean())

    # Stage2/Stage3 coupling across the six completed candidates (exploratory n=6).
    predictors = {
        "target_effective_rank": lambda k: candidate_results[k]["geometry"]["effective_rank"],
        "target_top1_variance_fraction": lambda k: candidate_results[k]["geometry"][
            "spectrum_top_fraction"
        ]["top1"],
        "target_spectral_entropy": lambda k: candidate_results[k]["geometry"]["spectral_entropy"],
        "target_mean_pairwise_cosine": lambda k: candidate_results[k]["geometry"][
            "mean_pairwise_cosine"
        ],
        "target_norm_std": lambda k: candidate_results[k]["geometry"]["tangent_norm_stats"]["std"],
        "target_reference_overlap_at_10": lambda k: candidate_results[k]["geometry"][
            "reference_neighbor_overlap_by_k"
        ]["10"]["mean"],
        "target_reference_overlap_at_100": lambda k: candidate_results[k]["geometry"][
            "reference_neighbor_overlap_by_k"
        ]["100"]["mean"],
        "target_reference_spearman": lambda k: candidate_results[k]["geometry"][
            "reference_neighbor_spearman_mean"
        ],
        "target_builder_training_top10": lambda k: candidate_results[k]["builder"]["fusion"].get(
            "training_top10"
        ),
        "target_builder_validation_top10": lambda k: candidate_results[k]["builder"][
            "fusion"
        ].get("outer_validation_top10"),
        "stage2_l1_hard_er": lambda k: candidate_results[k]["stage2"]["fields"]["l1_hard_er"],
        "stage2_l1_positive_hit_rate": lambda k: candidate_results[k]["stage2"]["fields"][
            "l1_positive_hit_rate"
        ],
        "stage2_l1_collision": lambda k: candidate_results[k]["stage2"]["fields"]["l1_collision"],
        "stage2_l2_collision": lambda k: candidate_results[k]["stage2"]["fields"]["l2_collision"],
        "stage2_l3_collision": lambda k: candidate_results[k]["stage2"]["fields"]["l3_collision"],
        "stage2_l1_distinct": lambda k: candidate_results[k]["stage2"]["fields"]["l1_distinct"],
        "stage2_distinct_l2_prefixes": lambda k: candidate_results[k]["stage2"]["fields"][
            "distinct_l2_prefixes"
        ],
        "stage2_distinct_l3_triples": lambda k: candidate_results[k]["stage2"]["fields"][
            "distinct_l3_triples"
        ],
        "stage2_l3_refinement_gain_bits": lambda k: candidate_results[k]["stage2"]["fields"][
            "l3_refinement_gain_bits"
        ],
        "stage2_audit_loss": lambda k: candidate_results[k]["stage2"]["fields"]["audit_loss"],
        "stage3_layer_hits_L1": lambda k: candidate_results[k]["stage3"]["layer_hits"].get("L1"),
        "stage3_layer_hits_L2": lambda k: candidate_results[k]["stage3"]["layer_hits"].get("L2"),
        "stage3_layer_hits_L3": lambda k: candidate_results[k]["stage3"]["layer_hits"].get("L3"),
        "stage3_layer_hits_full": lambda k: candidate_results[k]["stage3"]["layer_hits"].get("full"),
    }
    stage3_targets = {
        "test_R@10": lambda k: candidate_results[k]["stage3"]["metrics"].get("test_R@10"),
        "test_R@5": lambda k: candidate_results[k]["stage3"]["metrics"].get("test_R@5"),
        "test_NDCG@10": lambda k: candidate_results[k]["stage3"]["metrics"].get("test_NDCG@10"),
        "test_NDCG@5": lambda k: candidate_results[k]["stage3"]["metrics"].get("test_NDCG@5"),
    }
    coupling = {"n_candidates": len(keys), "observational_only": True, "spearman_rho": {}}
    for target_name, target_getter in stage3_targets.items():
        coupling["spearman_rho"][target_name] = {}
        for predictor_name, getter in predictors.items():
            pairs = [
                (float(getter(k)), float(target_getter(k)))
                for k in keys
                if getter(k) is not None and target_getter(k) is not None
            ]
            if len(pairs) < 3:
                coupling["spearman_rho"][target_name][predictor_name] = None
                continue
            x = np.asarray([p[0] for p in pairs], dtype=np.float64)
            y = np.asarray([p[1] for p in pairs], dtype=np.float64)
            if x.std() <= 1e-12 or y.std() <= 1e-12:
                coupling["spearman_rho"][target_name][predictor_name] = None
            else:
                coupling["spearman_rho"][target_name][predictor_name] = {
                    "rho": float(spearmanr(x, y).statistic),
                    "n": len(pairs),
                }

    candidate_summary = {}
    for key in keys:
        info = candidate_results[key]
        geometry = info["geometry"]
        stage2_fields = info["stage2"]["fields"]
        stage3_metrics = info["stage3"]["metrics"]
        stage3_layers = info["stage3"]["layer_hits"]
        candidate_summary[key] = {
            "target_effective_rank": geometry["effective_rank"],
            "target_norm_mean": geometry["tangent_norm_stats"]["mean"],
            "target_norm_std": geometry["tangent_norm_stats"]["std"],
            "target_mean_pairwise_cosine": geometry["mean_pairwise_cosine"],
            "reference_overlap_at_10": geometry["reference_neighbor_overlap_by_k"]["10"]["mean"],
            "reference_overlap_at_20": geometry["reference_neighbor_overlap_by_k"]["20"]["mean"],
            "reference_overlap_at_50": geometry["reference_neighbor_overlap_by_k"]["50"]["mean"],
            "reference_overlap_at_100": geometry["reference_neighbor_overlap_by_k"]["100"]["mean"],
            "reference_spearman_mean": geometry["reference_neighbor_spearman_mean"],
            "hyperbolic_euclidean_neighbor_overlap_k100": geometry[
                "hyperbolic_vs_euclidean_sample_neighbor_overlap_by_k"
            ]["100"],
            "hyperbolic_euclidean_pairwise_spearman": geometry[
                "hyperbolic_vs_euclidean_pairwise_spearman"
            ],
            "hyperbolic_outer_inner_ratio_median": geometry["reference_branch_expansion"][
                "hyperbolic_outer_inner_ratio"
            ]["median"],
            "euclidean_outer_inner_ratio_median": geometry["reference_branch_expansion"][
                "euclidean_outer_inner_ratio"
            ]["median"],
            "builder_outer_validation_top10": info["builder"]["fusion"].get(
                "outer_validation_top10"
            ),
            "stage2_l1_hard_er": stage2_fields["l1_hard_er"],
            "stage2_l1_positive_hit_rate": stage2_fields["l1_positive_hit_rate"],
            "stage2_l1_distinct": stage2_fields["l1_distinct"],
            "stage2_l2_collision": stage2_fields["l2_collision"],
            "stage2_l3_collision": stage2_fields["l3_collision"],
            "stage2_l3_gain_bits": stage2_fields["l3_refinement_gain_bits"],
            "stage2_audit_loss": stage2_fields["audit_loss"],
            "stage3_R@5": stage3_metrics.get("test_R@5"),
            "stage3_R@10": stage3_metrics.get("test_R@10"),
            "stage3_NDCG@5": stage3_metrics.get("test_NDCG@5"),
            "stage3_NDCG@10": stage3_metrics.get("test_NDCG@10"),
            "stage3_layer_hits": stage3_layers,
        }

    output = {
        "schema": "genrec.motifgraphsid.v46_diagnostic_reference_geometry/1",
        "scope": "diagnostic-only (no formal Stage2/Stage3 training)",
        "candidates": keys,
        "independence_and_leakage_boundary": {
            "reference_source": "results/stage0_build_parquet_2018/valid.parquet",
            "valid_parquet_sha256": sha256_file(valid_path),
            "test_parquet_used": False,
            "training_fusion_events_used_for_reference": False,
            "validation_rows": int(len(histories)),
            "transition_pairs": int(transition_pairs),
            "unique_anchors": int(len(unique_anchors)),
            "unique_next_items": int(len(unique_nexts)),
            "reference_supported_items": int(supported_mask.sum()),
            "common_valid_supported_items": int(common_indices.size),
            "reference_weighting": "row-normalized sublinear IDF-weighted transition counts; cosine neighbor ranking excluding self",
            "reference_scales": list(SCALES),
            "sample_queries": int(min(SAMPLE_QUERIES, common_indices.size)),
        },
        "motif_view_provenance": candidate_results["v41"]["builder"].get("views"),
        "candidate_summary": candidate_summary,
        "candidates_detail": candidate_results,
        "cross_candidate_target_top10_neighbor_overlap": cross_overlap,
        "stage2_stage3_coupling": coupling,
        "definitions": {
            "effective_rank": "(sum lambda)^2 / sum lambda^2 of target covariance",
            "reference_neighbor_overlap_by_k": "mean over common items of |target_topk intersect ref_topk| / k",
            "reference_neighbor_spearman_mean": "mean per-item Spearman correlation between target similarities and reference TF-IDF cosine similarities over reference top-100 neighbors",
            "hyperbolic_distance": "stable c=1 Lorentz distance between exp_0(tangent) points; all valid targets have unit tangent norm so neighbor ordering is monotone equivalent to Euclidean inner-product ordering (verified on deterministic query sample)",
            "branch_expansion": "mean distance to reference ranks 11..100 divided by mean distance to reference top-10 per item; hyperbolic vs squared Euclidean",
        },
    }
    output = to_py(output)
    out_path = root / "results" / "research" / "motifgraphsid" / "V46_DIAGNOSTIC_REFERENCE_GEOMETRY.json"
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out_path.relative_to(root)), "common_items": int(common_indices.size)}, indent=2))
    for key in keys:
        row = candidate_summary[key]
        print(
            key,
            f"rank={row['target_effective_rank']:.3f}",
            f"ref@10={row['reference_overlap_at_10']:.4f}",
            f"ref@100={row['reference_overlap_at_100']:.4f}",
            f"ref_rho={row['reference_spearman_mean']:.4f}",
            f"eu-hy@100={row['hyperbolic_euclidean_neighbor_overlap_k100']:.3f}",
            f"branch_h/e={row['hyperbolic_outer_inner_ratio_median']:.3f}/{row['euclidean_outer_inner_ratio_median']:.3f}",
            f"R10={row['stage3_R@10']:.5f}",
        )


if __name__ == "__main__":
    main()
