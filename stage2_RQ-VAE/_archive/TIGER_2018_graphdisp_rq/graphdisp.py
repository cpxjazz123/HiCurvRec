"""Issue #465: neighbour-degree dispersion and stratified L1 codebook init.

The signal is computed once from the frozen 2018 training undirected graph.
Only the first-level codebook initialization uses it; the training loss,
gradients, L2/L3 initialization and SID export remain baseline code paths.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.cluster import KMeans

SEED = 42

TRAIN_SHA256 = "813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790"
ITEMS_SHA256 = "d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d"
GRAPH_SHA256 = "21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b"

GRAPH_DIR = ("assets", "behavior_graph_2018")
TRAIN_REL = ("results", "stage0_build_parquet_2018", "train.parquet")


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if all((candidate / marker).is_dir() for marker in
               ("stage2_RQ-VAE", "results", "stage1_GeneEmbedding")):
            return candidate
    raise FileNotFoundError("repository root not found above " + str(here))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_input(path: Path, expected: str, label: str) -> str:
    actual = _sha256(path)
    if actual != expected:
        raise ValueError(f"{label} sha256 mismatch: {actual} != {expected}")
    return actual


def load_graph(root: Path | str | None = None):
    """Load the hash-bound undirected CSR and identity item mapping."""
    root = Path(root) if root is not None else repo_root()
    graph_dir = root.joinpath(*GRAPH_DIR)
    graph_path = graph_dir / "undirected.npz"
    item_path = graph_dir / "item_ids.npy"
    train_path = root.joinpath(*TRAIN_REL)
    verify_input(graph_path, GRAPH_SHA256, "graph")
    verify_input(item_path, ITEMS_SHA256, "item ids")
    verify_input(train_path, TRAIN_SHA256, "train parquet")
    with np.load(graph_path, allow_pickle=False) as data:
        required = {"data", "indices", "indptr", "shape"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError("graph CSR lacks " + ", ".join(sorted(missing)))
        values = np.asarray(data["data"], dtype=np.float64)
        indices = np.asarray(data["indices"], dtype=np.int64)
        indptr = np.asarray(data["indptr"], dtype=np.int64)
        shape = tuple(int(value) for value in data["shape"])
    if len(shape) != 2 or shape[0] != shape[1]:
        raise ValueError("graph shape is not square")
    n = shape[0]
    if indptr.shape != (n + 1,) or int(indptr[-1]) != len(indices) or len(indices) != len(values):
        raise ValueError("graph CSR arrays disagree")
    if np.any(values != 1.0):
        raise ValueError("undirected graph must carry unit edge counts")
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    if np.any(indices < 0) or np.any(indices >= n):
        raise ValueError("graph item index outside the node table")
    adjacency = sparse.csr_matrix((values, (rows, indices)), shape=(n, n))
    adjacency.sum_duplicates()
    adjacency.sort_indices()
    if (adjacency - adjacency.T).nnz != 0:
        raise ValueError("undirected graph is not symmetric")
    item_ids = np.asarray(np.load(item_path), dtype=np.int64)
    if item_ids.shape != (n,):
        raise ValueError("item id table length disagrees with graph nodes")
    if not np.array_equal(item_ids, np.arange(n, dtype=np.int64)):
        raise ValueError("item ids are not the frozen contiguous 0..N-1 mapping")
    return adjacency, item_ids


def degree(adjacency: sparse.csr_matrix) -> np.ndarray:
    adjacency = adjacency.tocsr()
    return np.diff(adjacency.indptr).astype(np.int64)


def _disp_from_neighbor_degrees(adjacency: sparse.csr_matrix,
                                neighbor_degrees: np.ndarray,
                                degrees: np.ndarray,
                                valid: np.ndarray) -> np.ndarray:
    adjacency = adjacency.tocsr()
    out = np.zeros(adjacency.shape[0], dtype=np.float64)
    for node in range(adjacency.shape[0]):
        if not bool(valid[node]):
            continue
        start, end = int(adjacency.indptr[node]), int(adjacency.indptr[node + 1])
        neighbors = adjacency.indices[start:end]
        values = np.asarray(neighbor_degrees[neighbors], dtype=np.float64)
        if values.size == 0:
            continue
        mean = float(values.mean())
        std = float(values.std(ddof=0))
        out[node] = std / max(1.0, mean)
    return out


def dispersion(adjacency: sparse.csr_matrix):
    """Return ``(disp, valid, degrees)`` for the undirected graph."""
    adjacency = adjacency.tocsr()
    degrees = degree(adjacency)
    valid = degrees >= 2
    disp = _disp_from_neighbor_degrees(adjacency, degrees, degrees, valid)
    if np.any(disp < 0) or not np.isfinite(disp).all():
        raise ValueError("invalid neighbour-degree dispersion")
    return disp, valid, degrees


def _quantiles(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {}
    points = np.quantile(values, [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
    names = ("min", "p01", "p05", "p25", "median", "p75", "p95", "p99", "max")
    return {name: float(value) for name, value in zip(names, points)}


def degree_buckets(degrees: np.ndarray, disp: np.ndarray, valid: np.ndarray) -> list[dict]:
    edges = (2, 3, 4, 5, 6, 8, 11, 16, 24, 32, 48, 64, 128, 256, 512, 1024)
    out: list[dict] = []
    for index, low in enumerate(edges):
        high = edges[index + 1] if index + 1 < len(edges) else None
        selected = valid & (degrees >= low)
        if high is not None:
            selected &= degrees < high
        values = disp[selected]
        if values.size == 0:
            continue
        out.append({
            "low": int(low),
            "high": None if high is None else int(high),
            "count": int(values.size),
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
            "min": float(values.min()),
            "max": float(values.max()),
        })
    return out


def disp_stats(disp: np.ndarray, valid: np.ndarray, degrees: np.ndarray) -> dict:
    disp = np.asarray(disp, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    degrees = np.asarray(degrees, dtype=np.int64)
    if disp.shape != valid.shape or disp.shape != degrees.shape:
        raise ValueError("disp/valid/degree shape mismatch")
    values = disp[valid]
    if values.size == 0:
        raise ValueError("no valid item for dispersion statistics")
    rho = spearmanr(values, degrees[valid]).statistic
    return {
        "nodes": int(disp.size),
        "valid_nodes": int(valid.sum()),
        "masked_nodes": int((~valid).sum()),
        "isolated_nodes": int((degrees == 0).sum()),
        "disp_quantiles": _quantiles(values),
        "disp_histogram": {
            "bins": [float(value) for value in np.linspace(0.0, float(values.max()) + 1e-12, 21)],
            "counts": [int(value) for value in np.histogram(
                values, bins=np.linspace(0.0, float(values.max()) + 1e-12, 21))[0]],
        },
        "degree_quantiles": _quantiles(degrees[valid]),
        "disp_degree_spearman": None if not np.isfinite(rho) else float(rho),
        "degree_buckets": degree_buckets(degrees, disp, valid),
    }


def neighbor_permutation_control(adjacency: sparse.csr_matrix, *,
                                 seed: int = SEED) -> dict:
    """Local multiset-invariant and global degree-label permutation controls."""
    adjacency = adjacency.tocsr()
    disp, valid, degrees = dispersion(adjacency)
    rng = np.random.default_rng(int(seed))
    local_disp = np.zeros(adjacency.shape[0], dtype=np.float64)
    for node in range(adjacency.shape[0]):
        if not bool(valid[node]):
            continue
        start, end = int(adjacency.indptr[node]), int(adjacency.indptr[node + 1])
        values = np.asarray(degrees[adjacency.indices[start:end]], dtype=np.float64)
        rng.shuffle(values)
        mean = float(values.mean())
        std = float(values.std(ddof=0))
        local_disp[node] = std / max(1.0, mean)
    local_delta = local_disp[valid] - disp[valid]
    global_degrees = rng.permutation(degrees)
    global_disp = _disp_from_neighbor_degrees(adjacency, global_degrees, global_degrees, valid)
    global_delta = global_disp[valid] - disp[valid]
    global_rho = spearmanr(disp[valid], global_disp[valid]).statistic
    return {
        "seed": int(seed),
        "valid_nodes": int(valid.sum()),
        "local_multiset": {
            "changed_rows": int((np.abs(local_delta) > 1e-12).sum()),
            "mean_abs_delta": float(np.abs(local_delta).mean()) if local_delta.size else 0.0,
            "max_abs_delta": float(np.abs(local_delta).max()) if local_delta.size else 0.0,
        },
        "global_degree_labels": {
            "changed_rows": int((np.abs(global_delta) > 1e-12).sum()),
            "mean_abs_delta": float(np.abs(global_delta).mean()) if global_delta.size else 0.0,
            "p95_abs_delta": float(np.quantile(np.abs(global_delta), 0.95)) if global_delta.size else 0.0,
            "max_abs_delta": float(np.abs(global_delta).max()) if global_delta.size else 0.0,
            "disp_spearman": None if not np.isfinite(global_rho) else float(global_rho),
        },
    }


def layer_boundaries(disp: np.ndarray, valid: np.ndarray) -> list[float]:
    disp = np.asarray(disp, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if not bool(valid.any()):
        raise ValueError("no valid item for dispersion strata")
    return [float(value) for value in np.quantile(disp[valid], [0.25, 0.5, 0.75])]


def layer_assignment(signal: np.ndarray, valid: np.ndarray,
                     boundaries: list[float] | np.ndarray) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    boundaries = np.asarray(boundaries, dtype=np.float64)
    if signal.shape != valid.shape or boundaries.shape != (3,):
        raise ValueError("signal/valid/boundaries shape mismatch")
    assignment = np.full(signal.shape, -1, dtype=np.int64)
    if np.ptp(boundaries) <= 1e-15:
        assignment[valid] = 0
        return assignment
    assignment[valid] = np.digitize(signal[valid], boundaries, right=False).astype(np.int64)
    return assignment


def layer_quotas(counts: np.ndarray, total: int = 256) -> list[int]:
    counts = np.asarray(counts, dtype=np.int64)
    if counts.ndim != 1 or np.any(counts < 0) or int(counts.sum()) <= 0:
        raise ValueError("layer counts must be a non-empty non-negative vector")
    total = int(total)
    raw = counts.astype(np.float64) * total / float(counts.sum())
    quota = np.floor(raw).astype(np.int64)
    remainder = total - int(quota.sum())
    if remainder > 0:
        order = np.argsort(-(raw - quota), kind="stable")
        quota[order[:remainder]] += 1
    if int(quota.sum()) != total:
        raise RuntimeError("largest-remainder quota failed")
    return [int(value) for value in quota]


def _kmeans_centers(samples: np.ndarray, n: int, seed: int) -> tuple[np.ndarray, int]:
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 2 or len(samples) == 0:
        raise ValueError("KMeans layer has no samples")
    if n <= 0:
        return np.empty((0, samples.shape[1]), dtype=np.float64), 0
    fit = min(int(n), len(samples))
    centers = KMeans(n_clusters=fit, n_init="auto", random_state=int(seed)).fit(samples).cluster_centers_
    fallback = int(n) - fit
    if fallback > 0:
        rng = np.random.default_rng(int(seed))
        extra = samples[rng.choice(len(samples), size=fallback, replace=True)]
        centers = np.concatenate([centers, extra], axis=0)
    if centers.shape != (int(n), samples.shape[1]):
        raise RuntimeError("KMeans center count mismatch")
    return centers, fallback


def stratified_centers(features: np.ndarray, signal: np.ndarray, valid: np.ndarray, *,
                       n_clusters: int = 256, seed: int = SEED) -> tuple[np.ndarray, dict]:
    """Build first-level centers; constant signal falls back to baseline."""
    features = np.asarray(features, dtype=np.float64)
    signal = np.asarray(signal, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if features.ndim != 2 or features.shape[0] != signal.shape[0] or signal.shape != valid.shape:
        raise ValueError("features/signal/valid shape mismatch")
    if not bool(valid.any()):
        raise ValueError("no valid training item for stratified initialization")
    unique = np.unique(signal[valid])
    single = unique.size <= 1
    if single:
        boundaries = [float(unique[0]), float(unique[0]), float(unique[0])] if unique.size else [0.0, 0.0, 0.0]
        layers = layer_assignment(signal, np.ones_like(valid), boundaries)
        sample_mask = np.ones(len(features), dtype=bool)
        counts = np.asarray([int(sample_mask.sum())], dtype=np.int64)
        quotas = [int(n_clusters)]
    else:
        boundaries = layer_boundaries(signal, valid)
        layers = layer_assignment(signal, valid, boundaries)
        counts = np.bincount(layers[valid], minlength=4).astype(np.int64)
        quotas = layer_quotas(counts, int(n_clusters))
        sample_mask = valid
    centers_parts: list[np.ndarray] = []
    actual: list[int] = []
    fallback: list[int] = []
    if single:
        centers, fb = _kmeans_centers(features[sample_mask], quotas[0], seed)
        centers_parts.append(centers)
        actual.append(int(len(centers)))
        fallback.append(int(fb))
    else:
        for layer, quota in enumerate(quotas):
            layer_mask = sample_mask & (layers == layer)
            samples = features[layer_mask]
            if int(quota) == 0:
                centers = np.empty((0, features.shape[1]), dtype=np.float64)
                actual.append(0)
                fallback.append(0)
            elif len(samples) == 0:
                raise ValueError(f"layer {layer} has a positive quota but no samples")
            else:
                centers, fb = _kmeans_centers(samples, int(quota), int(seed))
                actual.append(int(len(centers)))
                fallback.append(int(fb))
            centers_parts.append(centers)
    centers = np.concatenate(centers_parts, axis=0).astype(np.float32)
    if centers.shape != (int(n_clusters), features.shape[1]):
        raise RuntimeError("stratified center shape mismatch")
    digest = hashlib.sha256()
    digest.update(centers.astype(np.float32).tobytes())
    digest.update(np.asarray(boundaries, dtype=np.float64).tobytes())
    meta = {
        "schema": "genrec.issue465.stratified_init/1",
        "mode": "single_layer" if single else "four_layer",
        "rows": int(len(features)),
        "valid_rows": int(valid.sum()),
        "boundaries": [float(value) for value in boundaries],
        "layer_counts": [int(value) for value in counts],
        "quotas": [int(value) for value in quotas],
        "actual_centers": actual,
        "fallback_centers": fallback,
        "single_layer_includes_invalid": bool(single),
        "kmeans": {"n_init": "auto", "random_state": int(seed), "n_clusters": int(n_clusters)},
        "centers_sha256": digest.hexdigest(),
        "signal_sha256": disp_sha256(signal, valid),
        "valid_sha256": hashlib.sha256(valid.astype(np.uint8).tobytes()).hexdigest(),
    }
    return centers, meta


def degree_replacement_control(disp: np.ndarray, degrees: np.ndarray,
                               valid: np.ndarray) -> dict:
    """Use degree directly in place of disp and compare the four strata."""
    disp = np.asarray(disp, dtype=np.float64)
    degrees = np.asarray(degrees, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    disp_boundaries = layer_boundaries(disp, valid)
    degree_boundaries = layer_boundaries(degrees, valid)
    disp_layers = layer_assignment(disp, valid, disp_boundaries)
    degree_layers = layer_assignment(degrees, valid, degree_boundaries)
    disp_counts = np.bincount(disp_layers[valid], minlength=4).astype(np.int64)
    degree_counts = np.bincount(degree_layers[valid], minlength=4).astype(np.int64)
    return {
        "disp_boundaries": disp_boundaries,
        "degree_boundaries": degree_boundaries,
        "disp_layer_counts": [int(value) for value in disp_counts],
        "degree_layer_counts": [int(value) for value in degree_counts],
        "disp_quotas": layer_quotas(disp_counts, 256),
        "degree_quotas": layer_quotas(degree_counts, 256),
        "changed_rows": int((disp_layers[valid] != degree_layers[valid]).sum()),
        "valid_rows": int(valid.sum()),
    }


def disp_sha256(disp: np.ndarray, valid: np.ndarray) -> str:
    disp = np.ascontiguousarray(np.asarray(disp, dtype=np.float64))
    valid = np.ascontiguousarray(np.asarray(valid, dtype=np.uint8))
    digest = hashlib.sha256()
    digest.update(str(disp.shape).encode())
    digest.update(disp.tobytes())
    digest.update(valid.tobytes())
    return digest.hexdigest()
