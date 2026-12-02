"""Issue #463: directed transition asymmetry (source-sink role).

The role is computed from the frozen 2018 training transition CSRs.  Forward
rows are sources and reverse rows are destinations, so ``out - in`` measures
direction imbalance after normalising by the total transition degree.  The
training readout never rebuilds the graph.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.stats import spearmanr
import torch

SEED = 42

TRAIN_SHA256 = "813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790"
ITEMS_SHA256 = "d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d"
FORWARD_SHA256 = "775f99b72897e3b3045d81b31fc0432f5e936da2aec3b1eb67524ba6267ba0fc"
REVERSE_SHA256 = "686feaf9df3893aae9147e6a14de9ba0a19f65d4e278548dce6c3b872ef3e2af"
METADATA_SHA256 = "7b6ccc7f6d78498aad8a269cddfd0b47bcd3467ffd9b211167c4352012c08fa2"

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


def _load_csr(path: Path, expected: str, label: str) -> sparse.csr_matrix:
    verify_input(path, expected, label)
    with np.load(path, allow_pickle=False) as data:
        required = {"data", "indices", "indptr", "shape"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"{label} CSR lacks " + ", ".join(sorted(missing)))
        values = np.asarray(data["data"], dtype=np.float64)
        indices = np.asarray(data["indices"], dtype=np.int64)
        indptr = np.asarray(data["indptr"], dtype=np.int64)
        shape = tuple(int(value) for value in data["shape"])
    if len(shape) != 2 or shape[0] != shape[1]:
        raise ValueError(f"{label} shape is not square")
    n = shape[0]
    if indptr.shape != (n + 1,) or int(indptr[-1]) != len(indices) or len(indices) != len(values):
        raise ValueError(f"{label} CSR arrays disagree")
    if np.any(values < 0) or not np.isfinite(values).all():
        raise ValueError(f"{label} contains an invalid count")
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    if np.any(rows < 0) or np.any(indices < 0) or np.any(indices >= n):
        raise ValueError(f"{label} item index outside the node table")
    matrix = sparse.csr_matrix((values, (rows, indices)), shape=(n, n))
    matrix.sum_duplicates()
    matrix.sort_indices()
    return matrix


def load_directed_graph(root: Path | str | None = None):
    """Load hash-bound forward/reverse CSRs and the identity item mapping."""
    root = Path(root) if root is not None else repo_root()
    graph_dir = root.joinpath(*GRAPH_DIR)
    metadata_path = graph_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    verify_input(metadata_path, METADATA_SHA256, "metadata")
    source = metadata.get("source", {})
    if source.get("results/stage0_build_parquet_2018/train.parquet") != TRAIN_SHA256:
        raise ValueError("metadata does not bind the frozen 2018 train parquet")
    train_path = root.joinpath(*TRAIN_REL)
    verify_input(train_path, TRAIN_SHA256, "train parquet")
    item_ids = np.asarray(np.load(graph_dir / "item_ids.npy"), dtype=np.int64)
    verify_input(graph_dir / "item_ids.npy", ITEMS_SHA256, "item ids")
    if item_ids.shape != (int(metadata["nodes"]),):
        raise ValueError("item id table length disagrees with metadata nodes")
    if not np.array_equal(item_ids, np.arange(len(item_ids), dtype=np.int64)):
        raise ValueError("item ids are not the frozen contiguous 0..N-1 mapping")
    forward = _load_csr(graph_dir / "forward.npz", FORWARD_SHA256, "forward")
    reverse = _load_csr(graph_dir / "reverse.npz", REVERSE_SHA256, "reverse")
    if forward.shape != reverse.shape or forward.shape[0] != len(item_ids):
        raise ValueError("forward/reverse/item-id shapes disagree")
    return forward, reverse, item_ids, metadata


def asymmetry(forward: sparse.csr_matrix, reverse: sparse.csr_matrix):
    """Return ``(asym, valid, out, inn)`` for the forward/reverse CSRs."""
    forward = forward.tocsr()
    reverse = reverse.tocsr()
    if forward.shape != reverse.shape or forward.shape[0] != forward.shape[1]:
        raise ValueError("forward/reverse must be square and equal")
    n = forward.shape[0]
    out = np.diff(forward.indptr).astype(np.int64)
    inn = np.diff(reverse.indptr).astype(np.int64)
    # Cross-check the reverse row count against the forward column count.
    forward_col = np.bincount(forward.indices, minlength=n).astype(np.int64)
    reverse_col = np.bincount(reverse.indices, minlength=n).astype(np.int64)
    if not np.array_equal(inn, forward_col) or not np.array_equal(out, reverse_col):
        raise ValueError("forward and reverse CSRs are not transposes of each other")
    total = out + inn
    valid = total >= 2
    asym = np.zeros(n, dtype=np.float64)
    nonzero = total > 0
    asym[nonzero] = (out[nonzero] - inn[nonzero]) / total[nonzero].astype(np.float64)
    if np.any(~np.isfinite(asym)):
        raise ValueError("non-finite asymmetry value")
    return asym, valid, out, inn


def _quantiles(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {}
    points = np.quantile(values, [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
    names = ("min", "p01", "p05", "p25", "median", "p75", "p95", "p99", "max")
    return {name: float(value) for name, value in zip(names, points)}


def _degree_buckets(total: np.ndarray, asym: np.ndarray, valid: np.ndarray) -> list[dict]:
    edges = (2, 3, 4, 5, 6, 8, 11, 16, 24, 32, 48, 64, 128, 256, 512, 1024)
    buckets: list[dict] = []
    for index, low in enumerate(edges):
        high = edges[index + 1] if index + 1 < len(edges) else None
        selected = valid & (total >= low)
        if high is not None:
            selected &= total < high
        values = asym[selected]
        if values.size == 0:
            continue
        buckets.append({
            "low": int(low),
            "high": None if high is None else int(high),
            "count": int(values.size),
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
            "min": float(values.min()),
            "max": float(values.max()),
        })
    return buckets


def asym_stats(asym: np.ndarray, valid: np.ndarray, out: np.ndarray, inn: np.ndarray,
               directed_pairs: int, metadata_directed_pairs: int,
               readme_directed_pairs: int = 118942) -> dict:
    """Recomputable statistics for the source-sink role."""
    asym = np.asarray(asym, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    out = np.asarray(out, dtype=np.int64)
    inn = np.asarray(inn, dtype=np.int64)
    if asym.shape != valid.shape or asym.shape != out.shape or out.shape != inn.shape:
        raise ValueError("asym/valid/out/in shape mismatch")
    total = out + inn
    values = asym[valid]
    if values.size == 0:
        raise ValueError("no valid item for the asymmetry statistics")
    rho = spearmanr(values, total[valid]).statistic
    return {
        "nodes": int(asym.size),
        "valid_nodes": int(valid.sum()),
        "masked_nodes": int((~valid).sum()),
        "isolated_nodes": int((total == 0).sum()),
        "directed_pairs": int(directed_pairs),
        "metadata_directed_pairs": int(metadata_directed_pairs),
        "readme_directed_pairs": int(readme_directed_pairs),
        "metadata_minus_actual": int(metadata_directed_pairs - directed_pairs),
        "readme_minus_actual": int(readme_directed_pairs - directed_pairs),
        "asym_quantiles": _quantiles(values),
        "asym_histogram": {
            "bins": [float(value) for value in np.linspace(-1.0, 1.0, 21)],
            "counts": [int(value) for value in np.histogram(values, bins=np.linspace(-1.0, 1.0, 21))[0]],
        },
        "total_quantiles": _quantiles(total[valid]),
        "asym_total_spearman": None if not np.isfinite(rho) else float(rho),
        "degree_buckets": _degree_buckets(total, asym, valid),
    }


def direction_permutation_control(forward: sparse.csr_matrix, *, seed: int = SEED,
                                  fraction: float = 0.5) -> dict:
    """Reverse a random subset of upper-triangle edges and recompute asym."""
    if not 0.0 <= float(fraction) <= 1.0:
        raise ValueError("fraction must be in [0, 1]")
    coo = forward.tocoo()
    upper = coo.row < coo.col
    upper_count = int(upper.sum())
    rng = np.random.default_rng(int(seed))
    chosen = np.zeros(len(coo.row), dtype=bool)
    chosen_indices = np.flatnonzero(upper)
    if upper_count:
        draw = rng.random(upper_count) < float(fraction)
        chosen[chosen_indices] = draw
    rows = coo.row.copy()
    cols = coo.col.copy()
    rows[chosen], cols[chosen] = coo.col[chosen], coo.row[chosen]
    modified = sparse.csr_matrix((coo.data, (rows, cols)), shape=forward.shape)
    modified.sum_duplicates()
    modified_reverse = modified.T.tocsr()
    base_asym, base_valid, _, _ = asymmetry(forward, forward.T.tocsr())
    perm_asym, perm_valid, _, _ = asymmetry(modified, modified_reverse)
    both = base_valid & perm_valid
    delta = perm_asym[both] - base_asym[both]
    rho = spearmanr(base_asym[both], perm_asym[both]).statistic if int(both.sum()) else float("nan")
    return {
        "seed": int(seed),
        "fraction": float(fraction),
        "upper_edges": upper_count,
        "reversed_edges": int(chosen.sum()),
        "modified_directed_pairs": int(modified.nnz),
        "valid_nodes_before": int(base_valid.sum()),
        "valid_nodes_after": int(perm_valid.sum()),
        "valid_changed": int((base_valid != perm_valid).sum()),
        "rows_compared": int(both.sum()),
        "changed_rows": int((np.abs(delta) > 1e-12).sum()),
        "mean_abs_delta": float(np.abs(delta).mean()) if delta.size else 0.0,
        "p95_abs_delta": float(np.quantile(np.abs(delta), 0.95)) if delta.size else 0.0,
        "max_abs_delta": float(np.abs(delta).max()) if delta.size else 0.0,
        "asym_spearman": None if not np.isfinite(rho) else float(rho),
    }


def asym_sha256(asym: np.ndarray, valid: np.ndarray) -> str:
    asym = np.ascontiguousarray(np.asarray(asym, dtype=np.float64))
    valid = np.ascontiguousarray(np.asarray(valid, dtype=np.uint8))
    digest = hashlib.sha256()
    digest.update(str(asym.dtype).encode())
    digest.update(str(asym.shape).encode())
    digest.update(asym.tobytes())
    digest.update(valid.tobytes())
    return digest.hexdigest()


@torch.no_grad()
def rolebar(pi: torch.Tensor, values, valid) -> torch.Tensor:
    """Mass-weighted per-code mean of a one-dimensional item signal."""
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
def degree_replacement_control(pi: torch.Tensor, asym, total, valid) -> dict:
    """Compare the rolebar sequence with a direct out+in replacement."""
    asymbar = rolebar(pi, asym, valid)
    degreebar = rolebar(pi, total, valid)
    difference = asymbar - degreebar
    if asymbar.numel() > 1:
        centered_a = asymbar - asymbar.mean()
        centered_d = degreebar - degreebar.mean()
        denom = float((centered_a.square().sum() * centered_d.square().sum()).sqrt())
        pearson = float((centered_a * centered_d).sum() / denom) if denom > 0 else None
    else:
        pearson = None
    return {
        "codes": int(asymbar.numel()),
        "asymbar": [float(value) for value in asymbar.tolist()],
        "degreebar": [float(value) for value in degreebar.tolist()],
        "max_abs_difference": float(difference.abs().max()),
        "mean_abs_difference": float(difference.abs().mean()),
        "pearson": pearson,
    }


@torch.no_grad()
def asym_bias(pi: torch.Tensor, asym, valid, eta: float) -> torch.Tensor:
    """Item-by-code ``eta*(asym_i - asymbar_k)^2 * valid_i`` bias."""
    eta = float(eta)
    if eta < 0:
        raise ValueError("eta must be non-negative")
    pi = torch.as_tensor(pi, dtype=torch.float32)
    if pi.ndim != 2:
        raise ValueError("soft assignment must be a matrix")
    asym = torch.as_tensor(asym, dtype=pi.dtype, device=pi.device).view(-1)
    valid = torch.as_tensor(valid, dtype=torch.bool, device=pi.device).view(-1)
    if asym.shape != valid.shape or asym.numel() != pi.shape[0]:
        raise ValueError("asym/valid must have one entry per assignment row")
    if eta == 0.0:
        return torch.zeros_like(pi)
    weight = valid.to(pi.dtype)
    mass = (pi * weight[:, None]).sum(dim=0)
    weighted = (pi * (asym * weight)[:, None]).sum(dim=0)
    denominator = torch.where(mass > 0, mass, torch.ones_like(mass))
    asymbar = torch.where(mass > 0, weighted / denominator, torch.zeros_like(mass))
    return eta * (asym[:, None] - asymbar[None, :]).pow(2) * weight[:, None]
