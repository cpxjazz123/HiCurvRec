"""Issue #378: frozen graph-diffusion coordinates and the hard-quantized readout.

The builder derives the target from the frozen 2018 training item graph.  The
training path only loads the hash-bound target and optimises a linear readout on
the public cumulative hard-quantized vector; it never re-runs the SVD.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse

SEED = 42
RANK = 32
SECOND_ORDER = 0.5
HUBER_DELTA = 1.0

TRAIN_SHA256 = "813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790"
ITEMS_SHA256 = "bec0dd070b4eb480413c84feeb7ab914ebb07ce0df6a43bfa8855aecc6143cc5"
GRAPH_SHA256 = "21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b"
METADATA_SHA256 = "7b6ccc7f6d78498aad8a269cddfd0b47bcd3467ffd9b211167c4352012c08fa2"

GRAPH_REL = ("assets", "behavior_graph_2018", "undirected.npz")
ITEMS_REL = ("assets", "behavior_graph_2018", "item_ids.npy")
METADATA_REL = ("assets", "behavior_graph_2018", "metadata.json")
TARGET_REL = ("results", "research", "issue378", "graph_coords.npz")


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if all((candidate / marker).is_dir() for marker in ("stage2_RQ-VAE", "results", "stage1_GeneEmbedding")):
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


def load_adjacency(path: Path | str | None = None) -> sparse.csr_matrix:
    """Load and validate the frozen undirected count CSR."""
    path = Path(path) if path is not None else repo_root().joinpath(*GRAPH_REL)
    verify_input(path, GRAPH_SHA256, "graph")
    with np.load(path, allow_pickle=False) as data:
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
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    if np.any(rows < 0) or np.any(indices < 0) or np.any(indices >= n):
        raise ValueError("graph item index outside the node table")
    if np.any(values < 0):
        raise ValueError("graph contains a negative count")
    matrix = sparse.csr_matrix((values, (rows, indices)), shape=(n, n))
    if (matrix - matrix.T).nnz != 0:
        raise ValueError("the frozen undirected graph is not symmetric")
    return matrix


def diffusion_matrix(adjacency) -> tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray]:
    """Return ``(S, G, degree)`` with the diagonal of ``G`` removed."""
    a = adjacency if sparse.issparse(adjacency) else sparse.csr_matrix(np.asarray(adjacency))
    a = a.tocsr().astype(np.float64)
    if a.shape[0] != a.shape[1]:
        raise ValueError("adjacency must be square")
    if (a - a.T).nnz != 0:
        raise ValueError("adjacency must be symmetric")
    degree = np.asarray(a.sum(axis=1)).ravel()
    if np.any(degree < 0):
        raise ValueError("negative degree")
    inv = np.zeros_like(degree)
    positive = degree > 0
    inv[positive] = 1.0 / np.sqrt(degree[positive])
    scale = sparse.diags(inv, format="csr")
    s = (scale @ a @ scale).tocsr()
    g = (s + SECOND_ORDER * (s @ s)).tocsr()
    g.setdiag(0.0)
    g.eliminate_zeros()
    return s, g, degree


def truncated_svd(matrix, rank: int = RANK, seed: int = SEED) -> np.ndarray:
    """Deterministic truncated SVD coordinates ``U * Sigma`` with a sign rule."""
    from scipy.sparse.linalg import svds

    dense_or_sparse = matrix if sparse.issparse(matrix) else sparse.csr_matrix(np.asarray(matrix))
    n = dense_or_sparse.shape[0]
    if dense_or_sparse.shape[0] != dense_or_sparse.shape[1]:
        raise ValueError("SVD input must be square")
    k = min(int(rank), n - 1)
    if k <= 0:
        raise ValueError("rank must be positive and smaller than the matrix")
    rng = np.random.default_rng(int(seed))
    v0 = rng.standard_normal(n)
    u, s, _ = svds(dense_or_sparse.astype(np.float64), k=k, which="LM",
                   v0=v0, tol=1e-10, maxiter=10000)
    order = np.argsort(s)[::-1]
    u = u[:, order]
    s = s[order]
    # Deterministic sign rule: the largest-magnitude entry of each left singular
    # vector is positive.  Degenerate subspaces are handled by subspace tests.
    for column in range(u.shape[1]):
        pivot = int(np.argmax(np.abs(u[:, column])))
        if u[pivot, column] < 0.0:
            u[:, column] *= -1.0
    return u * s[None, :]


def standardize(raw: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = np.asarray(raw, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if raw.ndim != 2 or valid.shape != (raw.shape[0],):
        raise ValueError("raw/valid shape mismatch")
    if not bool(valid.any()):
        raise ValueError("no valid row to standardise")
    mu = raw[valid].mean(axis=0)
    sd = raw[valid].std(axis=0, ddof=0)
    if np.any(sd <= 0):
        raise ValueError("a coordinate column has zero standard deviation")
    coords = np.zeros_like(raw)
    coords[valid] = (raw[valid] - mu) / sd
    return coords, mu, sd


def huber_values(diff: np.ndarray, delta: float = HUBER_DELTA) -> np.ndarray:
    diff = np.asarray(diff, dtype=np.float64)
    absolute = np.abs(diff)
    return np.where(absolute <= delta, 0.5 * diff * diff, absolute - 0.5 * delta)


def _digest_arrays(arrays: dict[str, np.ndarray], scalars: dict[str, object]) -> str:
    digest = hashlib.sha256()
    for key in ("raw", "coords", "mu", "sd", "valid", "item_ids"):
        array = np.ascontiguousarray(np.asarray(arrays[key]))
        digest.update(key.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    for key in sorted(scalars):
        digest.update(key.encode())
        digest.update(str(scalars[key]).encode())
    return digest.hexdigest()


def build_arrays(adjacency, item_ids, *, seed: int = SEED, rank: int = RANK) -> dict:
    """Build the target arrays from a (small or real) symmetric adjacency."""
    item_ids = np.asarray(item_ids, dtype=np.int64)
    n = int(adjacency.shape[0])
    if item_ids.shape != (n,) or not np.array_equal(np.sort(item_ids), np.arange(n, dtype=np.int64)):
        raise ValueError("item ids must be the frozen contiguous 0..N-1 mapping")
    _, g, degree = diffusion_matrix(adjacency)
    valid = degree > 0
    raw = truncated_svd(g, rank=rank, seed=seed).astype(np.float64)
    coords, mu, sd = standardize(raw, valid)
    arrays = {
        "raw": raw.astype(np.float32),
        "coords": coords.astype(np.float32),
        "mu": mu.astype(np.float32),
        "sd": sd.astype(np.float32),
        "valid": valid.astype(np.uint8),
        "item_ids": item_ids.astype(np.int64),
    }
    scalars = {
        "seed": int(seed), "rank": int(rank), "second_order": float(SECOND_ORDER),
        "graph_sha256": GRAPH_SHA256, "train_sha256": TRAIN_SHA256,
        "items_sha256": ITEMS_SHA256, "metadata_sha256": METADATA_SHA256,
    }
    arrays["content_digest"] = np.asarray(_digest_arrays(arrays, scalars))
    return {**arrays, **scalars}


def save_arrays(path: Path | str, payload: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {}
    for key, value in payload.items():
        if key in {"content_digest", "graph_sha256", "train_sha256", "items_sha256", "metadata_sha256"}:
            out[key] = np.asarray(str(value))
        elif key in {"seed", "rank"}:
            out[key] = np.asarray(int(value), dtype=np.int64)
        elif key == "second_order":
            out[key] = np.asarray(float(value), dtype=np.float32)
        else:
            out[key] = np.asarray(value)
    np.savez(path, **out)
    return path


class GraphTarget:
    """Hash-bound, row-wise-verified graph-coordinate target."""

    REQUIRED = {"raw", "coords", "mu", "sd", "valid", "item_ids", "content_digest",
                "graph_sha256", "train_sha256", "items_sha256", "metadata_sha256",
                "seed", "rank", "second_order"}

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path is not None else repo_root().joinpath(*TARGET_REL)
        if not self.path.is_file():
            raise FileNotFoundError("missing graph-coordinate target: " + str(self.path))
        with np.load(self.path, allow_pickle=False) as data:
            missing = self.REQUIRED.difference(data.files)
            if missing:
                raise ValueError("target lacks " + ", ".join(sorted(missing)))
            self.raw = np.asarray(data["raw"], dtype=np.float32)
            self.coords = np.asarray(data["coords"], dtype=np.float32)
            self.mu = np.asarray(data["mu"], dtype=np.float32)
            self.sd = np.asarray(data["sd"], dtype=np.float32)
            self.valid = np.asarray(data["valid"], dtype=bool)
            self.item_ids = np.asarray(data["item_ids"], dtype=np.int64)
            self.digest = str(data["content_digest"].item())
            hashes = {key: str(data[key].item()) for key in
                      ("graph_sha256", "train_sha256", "items_sha256", "metadata_sha256")}
            self.seed = int(data["seed"].item())
            self.rank = int(data["rank"].item())
            self.second_order = float(data["second_order"].item())
        if self.raw.ndim != 2 or self.coords.shape != self.raw.shape:
            raise ValueError("target coordinate shape mismatch")
        if self.mu.shape != (self.raw.shape[1],) or self.sd.shape != (self.raw.shape[1],):
            raise ValueError("target statistics shape mismatch")
        if self.valid.shape != (self.raw.shape[0],) or self.item_ids.shape != (self.raw.shape[0],):
            raise ValueError("target mask/item mapping shape mismatch")
        if not np.array_equal(np.sort(self.item_ids), np.arange(len(self.item_ids), dtype=np.int64)):
            raise ValueError("target item mapping is not the frozen contiguous index")
        if np.any(self.sd <= 0) or not np.isfinite(self.sd).all():
            raise ValueError("target has invalid column scale")
        expected = {
            "graph_sha256": GRAPH_SHA256, "train_sha256": TRAIN_SHA256,
            "items_sha256": ITEMS_SHA256, "metadata_sha256": METADATA_SHA256,
        }
        if hashes != expected:
            raise ValueError("target input hashes disagree with the frozen identities")
        arrays = {"raw": self.raw, "coords": self.coords, "mu": self.mu, "sd": self.sd,
                  "valid": self.valid.astype(np.uint8), "item_ids": self.item_ids}
        scalars = {"seed": self.seed, "rank": self.rank, "second_order": self.second_order,
                   **hashes}
        actual = _digest_arrays(arrays, scalars)
        if actual != self.digest:
            raise ValueError("target content digest mismatch")
        if self.valid.any():
            expected_coords = (self.raw[self.valid] - self.mu) / self.sd
            if not np.allclose(self.coords[self.valid], expected_coords, atol=5e-5, rtol=0.0):
                raise ValueError("target rows are not recomputable from raw/mu/sd")
        if np.any(self.coords[~self.valid] != 0.0):
            raise ValueError("isolated rows must carry zero coordinates")

    @property
    def coverage(self) -> float:
        return float(self.valid.mean())

    def tensors(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        return (torch.from_numpy(self.coords).to(device),
                torch.from_numpy(self.valid).to(device))


def build_readout(input_dim: int, output_dim: int = RANK) -> nn.Linear:
    head = nn.Linear(int(input_dim), int(output_dim), bias=True)
    nn.init.xavier_normal_(head.weight)
    nn.init.zeros_(head.bias)
    return head


def graph_coordinate_loss(head: nn.Module, quantized: torch.Tensor, target: torch.Tensor,
                          valid: torch.Tensor, *, weight: float = 1.0,
                          delta: float = HUBER_DELTA) -> torch.Tensor:
    """Mean Huber loss over valid rows and components, times ``weight``."""
    if float(weight) == 0.0:
        return quantized.sum() * 0.0
    prediction = head(quantized)
    valid = valid.to(dtype=torch.bool)
    if not bool(valid.any()):
        return prediction.sum() * 0.0
    diff = prediction[valid] - target[valid]
    absolute = diff.abs()
    huber = torch.where(absolute <= delta, 0.5 * diff * diff, absolute - 0.5 * delta)
    return float(weight) * huber.mean()


class RoleTarget:
    """Hash-bound issue #386 induced-role target (per-degree-bucket standardized)."""

    REQUIRED = {"coords", "log_counts", "counts", "bucket", "bucket_mu", "bucket_sd",
                "valid", "item_ids", "content_digest", "graph_sha256", "train_sha256",
                "items_sha256", "metadata_sha256", "seed", "roles"}

    def __init__(self, path: Path | str):
        self.path = Path(path)
        with np.load(self.path, allow_pickle=False) as data:
            missing = self.REQUIRED.difference(data.files)
            if missing:
                raise ValueError("role target lacks " + ", ".join(sorted(missing)))
            self.coords = np.asarray(data["coords"], dtype=np.float32)
            self.log_counts = np.asarray(data["log_counts"], dtype=np.float32)
            self.counts = np.asarray(data["counts"], dtype=np.int32)
            self.bucket = np.asarray(data["bucket"], dtype=np.int32)
            self.bucket_mu = np.asarray(data["bucket_mu"], dtype=np.float32)
            self.bucket_sd = np.asarray(data["bucket_sd"], dtype=np.float32)
            self.valid = np.asarray(data["valid"], dtype=bool)
            self.item_ids = np.asarray(data["item_ids"], dtype=np.int64)
            self.digest = str(data["content_digest"].item())
            hashes = {k: str(data[k].item()) for k in
                      ("graph_sha256", "train_sha256", "items_sha256", "metadata_sha256")}
            self.seed = int(data["seed"].item())
            self.roles = int(data["roles"].item())
        if self.coords.shape[1] != self.roles or self.log_counts.shape != self.coords.shape:
            raise ValueError("role target shape mismatch")
        if not np.isfinite(self.coords).all() or not np.isfinite(self.log_counts).all():
            raise ValueError("role target contains non-finite values")
        if (self.counts < 0).any():
            raise ValueError("role target contains negative induced counts")
        if self.counts.shape != self.coords.shape or self.bucket.shape != (len(self.coords),):
            raise ValueError("role target count/bucket shape mismatch")
        expected = {"graph_sha256": GRAPH_SHA256, "train_sha256": TRAIN_SHA256,
                    "items_sha256": ITEMS_SHA256, "metadata_sha256": METADATA_SHA256}
        if hashes != expected:
            raise ValueError("role target input hashes differ from the frozen identities")
        if not np.array_equal(np.sort(self.item_ids), np.arange(len(self.item_ids), dtype=np.int64)):
            raise ValueError("role target item mapping is not contiguous")
        digest = hashlib.sha256()
        for key in ("coords", "log_counts", "counts", "bucket", "bucket_mu", "bucket_sd",
                    "valid", "item_ids"):
            arr = np.ascontiguousarray(np.asarray(self.__dict__[key]))
            if key == "valid":
                arr = arr.astype(np.uint8)
            digest.update(key.encode()); digest.update(str(arr.dtype).encode())
            digest.update(str(arr.shape).encode()); digest.update(arr.tobytes())
        for key in sorted({"seed": self.seed, "roles": self.roles, **hashes}):
            digest.update(key.encode()); digest.update(str({"seed": self.seed, "roles": self.roles, **hashes}[key]).encode())
        if digest.hexdigest() != self.digest:
            raise ValueError("role target content digest mismatch")
        # Row-wise recompute inside each degree bucket; zero-variance columns are zero.
        for b in range(self.bucket_mu.shape[0]):
            rows = self.valid & (self.bucket == b)
            if not rows.any():
                continue
            good = self.bucket_sd[b] > 0
            if good.any():
                expected_coords = (self.log_counts[np.ix_(rows, np.where(good)[0])]
                                   - self.bucket_mu[b, good]) / self.bucket_sd[b, good]
                if not np.allclose(self.coords[np.ix_(rows, np.where(good)[0])], expected_coords,
                                   atol=5e-5, rtol=0.0):
                    raise ValueError("role target rows are not recomputable")
            if np.any(self.coords[np.ix_(rows, np.where(~good)[0])] != 0.0):
                raise ValueError("zero-variance role columns must be zero")
        if np.any(self.coords[~self.valid] != 0.0):
            raise ValueError("isolated role rows must be zero")

    @property
    def coverage(self) -> float:
        return float(self.valid.mean())

    def tensors(self, device: torch.device):
        return torch.from_numpy(self.coords).to(device), torch.from_numpy(self.valid).to(device)
