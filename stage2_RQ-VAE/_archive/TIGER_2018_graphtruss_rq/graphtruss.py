"""Issue #466: strongest-incident-edge triangle support and L2 bias."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.stats import spearmanr
import torch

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
    return np.diff(adjacency.tocsr().indptr).astype(np.int64)


def edge_support(adjacency: sparse.csr_matrix) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(support, maxsup, truss, valid, degree)``."""
    adjacency = adjacency.tocsr()
    degree = np.diff(adjacency.indptr).astype(np.int64)
    common = (adjacency @ adjacency).tocsr()
    rows = np.repeat(np.arange(adjacency.shape[0], dtype=np.int64), np.diff(adjacency.indptr))
    support = np.asarray(common[rows, adjacency.indices]).ravel().astype(np.float64)
    if support.shape != (len(adjacency.indices),):
        raise RuntimeError("edge support shape mismatch")
    maxsup = np.zeros(adjacency.shape[0], dtype=np.float64)
    np.maximum.at(maxsup, rows, support)
    valid = degree >= 2
    truss = np.zeros(adjacency.shape[0], dtype=np.float64)
    truss[valid] = maxsup[valid] / np.maximum(1.0, degree[valid] - 1.0)
    return support, maxsup, truss, valid, degree


def triangle_closure(adjacency: sparse.csr_matrix) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    adjacency = adjacency.tocsr()
    degree = np.diff(adjacency.indptr).astype(np.int64)
    binary = (adjacency > 0).astype(np.float64)
    a2 = adjacency @ adjacency
    triangle_count = 0.5 * np.asarray(a2.multiply(binary).sum(axis=1)).ravel()
    denominator = degree * (degree - 1) / 2.0
    valid = degree >= 2
    tau = np.zeros(adjacency.shape[0], dtype=np.float64)
    np.divide(triangle_count, denominator, out=tau, where=valid & (denominator > 0))
    return tau, valid, degree


def _quantiles(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {}
    points = np.quantile(values, [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
    names = ("min", "p01", "p05", "p25", "median", "p75", "p95", "p99", "max")
    return {name: float(value) for name, value in zip(names, points)}


def _buckets(degrees: np.ndarray, values: np.ndarray, valid: np.ndarray) -> list[dict]:
    edges = (2, 3, 4, 5, 6, 8, 11, 16, 24, 32, 48, 64, 128, 256, 512, 1024)
    out: list[dict] = []
    for index, low in enumerate(edges):
        high = edges[index + 1] if index + 1 < len(edges) else None
        selected = valid & (degrees >= low)
        if high is not None:
            selected &= degrees < high
        vals = values[selected]
        if vals.size == 0:
            continue
        out.append({"low": int(low), "high": None if high is None else int(high),
                    "count": int(vals.size), "mean": float(vals.mean()),
                    "std": float(vals.std(ddof=0)), "min": float(vals.min()),
                    "max": float(vals.max())})
    return out


def truss_stats(truss: np.ndarray, valid: np.ndarray, degrees: np.ndarray,
                support: np.ndarray, adjacency: sparse.csr_matrix) -> dict:
    truss = np.asarray(truss, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    degrees = np.asarray(degrees, dtype=np.int64)
    if truss.shape != valid.shape or truss.shape != degrees.shape:
        raise ValueError("truss/valid/degree shape mismatch")
    values = truss[valid]
    if values.size == 0:
        raise ValueError("no valid item for truss statistics")
    tau, tau_valid, _ = triangle_closure(adjacency)
    common = valid & tau_valid
    truss_deg_rho = spearmanr(values, degrees[valid]).statistic
    truss_tau_rho = spearmanr(truss[common], tau[common]).statistic
    return {
        "nodes": int(truss.size),
        "valid_nodes": int(valid.sum()),
        "masked_nodes": int((~valid).sum()),
        "isolated_nodes": int((degrees == 0).sum()),
        "truss_quantiles": _quantiles(values),
        "truss_histogram": {
            "bins": [float(value) for value in np.linspace(0.0, float(values.max()) + 1e-12, 21)],
            "counts": [int(value) for value in np.histogram(
                values, bins=np.linspace(0.0, float(values.max()) + 1e-12, 21))[0]],
        },
        "edge_support_quantiles": _quantiles(support),
        "degree_quantiles": _quantiles(degrees[valid]),
        "truss_degree_spearman": None if not np.isfinite(truss_deg_rho) else float(truss_deg_rho),
        "truss_tau_spearman": None if not np.isfinite(truss_tau_rho) else float(truss_tau_rho),
        "degree_buckets": _buckets(degrees, truss, valid),
    }


def _maxsup_from_edge_values(adjacency: sparse.csr_matrix,
                             edge_values: dict[tuple[int, int], float]) -> np.ndarray:
    adjacency = adjacency.tocsr()
    maxsup = np.zeros(adjacency.shape[0], dtype=np.float64)
    for row in range(adjacency.shape[0]):
        start, end = int(adjacency.indptr[row]), int(adjacency.indptr[row + 1])
        for col in adjacency.indices[start:end]:
            key = (row, int(col)) if row < int(col) else (int(col), row)
            maxsup[row] = max(maxsup[row], float(edge_values[key]))
    return maxsup


def edge_permutation_control(adjacency: sparse.csr_matrix, *,
                             seed: int = SEED) -> dict:
    """Shuffle the multiset of edge support values and recompute truss."""
    adjacency = adjacency.tocsr()
    support, maxsup, truss, valid, degrees = edge_support(adjacency)
    coo = sparse.triu(adjacency, k=1).tocoo()
    edges = list(zip(coo.row.astype(int), coo.col.astype(int)))
    if len(edges) != len(set(edges)):
        raise ValueError("duplicate undirected edge")
    values = []
    for row, col in edges:
        start, end = int(adjacency.indptr[row]), int(adjacency.indptr[row + 1])
        local = int(np.searchsorted(adjacency.indices[start:end], col)) + start
        if local >= end or int(adjacency.indices[local]) != col:
            raise ValueError("edge missing from CSR")
        values.append(float(support[local]))
    rng = np.random.default_rng(int(seed))
    shuffled = rng.permutation(np.asarray(values, dtype=np.float64))
    edge_values = {edge: float(value) for edge, value in zip(edges, shuffled)}
    perm_maxsup = _maxsup_from_edge_values(adjacency, edge_values)
    perm_truss = np.zeros(adjacency.shape[0], dtype=np.float64)
    perm_truss[valid] = perm_maxsup[valid] / np.maximum(1.0, degrees[valid] - 1.0)
    delta = perm_truss[valid] - truss[valid]
    rho = spearmanr(truss[valid], perm_truss[valid]).statistic
    return {
        "seed": int(seed),
        "valid_nodes": int(valid.sum()),
        "edges": int(len(edges)),
        "changed_rows": int((np.abs(delta) > 1e-12).sum()),
        "mean_abs_delta": float(np.abs(delta).mean()) if delta.size else 0.0,
        "p95_abs_delta": float(np.quantile(np.abs(delta), 0.95)) if delta.size else 0.0,
        "max_abs_delta": float(np.abs(delta).max()) if delta.size else 0.0,
        "truss_spearman": None if not np.isfinite(rho) else float(rho),
    }


def truss_sha256(truss: np.ndarray, valid: np.ndarray) -> str:
    truss = np.ascontiguousarray(np.asarray(truss, dtype=np.float64))
    valid = np.ascontiguousarray(np.asarray(valid, dtype=np.uint8))
    digest = hashlib.sha256()
    digest.update(str(truss.shape).encode())
    digest.update(truss.tobytes())
    digest.update(valid.tobytes())
    return digest.hexdigest()


@torch.no_grad()
def truss_bias(pi: torch.Tensor, truss, valid, eta: float) -> torch.Tensor:
    eta = float(eta)
    if eta < 0:
        raise ValueError("eta must be non-negative")
    pi = torch.as_tensor(pi, dtype=torch.float32)
    if pi.ndim != 2:
        raise ValueError("soft assignment must be a matrix")
    truss = torch.as_tensor(truss, dtype=pi.dtype, device=pi.device).view(-1)
    valid = torch.as_tensor(valid, dtype=torch.bool, device=pi.device).view(-1)
    if truss.shape != valid.shape or truss.numel() != pi.shape[0]:
        raise ValueError("truss/valid must have one entry per assignment row")
    if eta == 0.0:
        return torch.zeros_like(pi)
    weight = valid.to(pi.dtype)
    mass = (pi * weight[:, None]).sum(dim=0)
    weighted = (pi * (truss * weight)[:, None]).sum(dim=0)
    denominator = torch.where(mass > 0, mass, torch.ones_like(mass))
    trussbar = torch.where(mass > 0, weighted / denominator, torch.zeros_like(mass))
    return eta * (truss[:, None] - trussbar[None, :]).pow(2) * weight[:, None]


@torch.no_grad()
def rolebar(pi: torch.Tensor, values, valid) -> torch.Tensor:
    pi = torch.as_tensor(pi, dtype=torch.float32)
    if pi.ndim != 2:
        raise ValueError("soft assignment must be a matrix")
    values = torch.as_tensor(values, dtype=pi.dtype, device=pi.device).view(-1)
    valid = torch.as_tensor(valid, dtype=torch.bool, device=pi.device).view(-1)
    if values.shape != valid.shape or values.numel() != pi.shape[0]:
        raise ValueError("values/valid must have one entry per assignment row")
    weight = valid.to(pi.dtype)
    mass = (pi * weight[:, None]).sum(dim=0)
    weighted = (pi * (values * weight)[:, None]).sum(dim=0)
    denominator = torch.where(mass > 0, mass, torch.ones_like(mass))
    return torch.where(mass > 0, weighted / denominator, torch.zeros_like(mass))


@torch.no_grad()
def degree_replacement_control(pi: torch.Tensor, truss, degrees, valid) -> dict:
    trussbar = rolebar(pi, truss, valid)
    degreebar = rolebar(pi, degrees, valid)
    delta = trussbar - degreebar
    if trussbar.numel() > 1:
        centered_t = trussbar - trussbar.mean()
        centered_d = degreebar - degreebar.mean()
        denom = float((centered_t.square().sum() * centered_d.square().sum()).sqrt())
        pearson = float((centered_t * centered_d).sum() / denom) if denom > 0 else None
    else:
        pearson = None
    return {
        "codes": int(trussbar.numel()),
        "trussbar": [float(value) for value in trussbar.tolist()],
        "degreebar": [float(value) for value in degreebar.tolist()],
        "max_abs_difference": float(delta.abs().max()),
        "mean_abs_difference": float(delta.abs().mean()),
        "pearson": pearson,
    }
