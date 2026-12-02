"""Issue #456: triangle-closure intensity for the first-level RQ assignment.

The graph is the frozen 2018 training behavior graph.  ``tau(u)`` is the fraction
of existing edges among u's neighbors; degree < 2 is explicitly masked.  The
code-side bias is detached and enters only the first quantization level's
assignment cost.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy import sparse


GRAPH_REL = ("assets", "behavior_graph_2018", "undirected.npz")
ITEM_IDS_REL = ("assets", "behavior_graph_2018", "item_ids.npy")
GRAPH_SHA256 = "21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b"
ITEM_IDS_SHA256 = "d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d"
TRAIN_SHA256 = "813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790"
TRAIN_REL = ("results", "stage0_build_parquet_2018", "train.parquet")
ETA = 0.01


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if all((candidate / marker).is_dir() for marker in
               ("stage2_RQ-VAE", "results", "stage1_GeneEmbedding")):
            return candidate
    raise FileNotFoundError("repository root not found above " + str(here))


def load_graph(repo_root: Path | None = None) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Load and verify the frozen undirected training graph and item mapping."""
    root = Path(repo_root) if repo_root is not None else _repo_root()
    graph_path = root.joinpath(*GRAPH_REL)
    ids_path = root.joinpath(*ITEM_IDS_REL)
    train_path = root.joinpath(*TRAIN_REL)
    if _sha256(graph_path) != GRAPH_SHA256:
        raise ValueError("2018 undirected graph sha256 disagrees with the frozen asset")
    if _sha256(ids_path) != ITEM_IDS_SHA256:
        raise ValueError("2018 item-id mapping sha256 disagrees with the frozen asset")
    if _sha256(train_path) != TRAIN_SHA256:
        raise ValueError("2018 train.parquet sha256 disagrees with the frozen input")
    with np.load(graph_path, allow_pickle=False) as data:
        required = {"data", "indices", "indptr", "shape"}
        if not required.issubset(data.files):
            raise ValueError("undirected graph lacks " + ", ".join(sorted(required.difference(data.files))))
        values = np.asarray(data["data"], dtype=np.float64)
        indices = np.asarray(data["indices"], dtype=np.int64)
        indptr = np.asarray(data["indptr"], dtype=np.int64)
        shape = tuple(int(value) for value in data["shape"])
    item_ids = np.load(ids_path, allow_pickle=False)
    if item_ids.shape != (shape[0],) or not np.array_equal(item_ids, np.arange(shape[0])):
        raise ValueError("item_ids must be the identity 0..N-1 mapping")
    matrix = sparse.csr_matrix((values, indices, indptr), shape=shape)
    if (matrix - matrix.T).nnz != 0:
        raise ValueError("behavior graph is not symmetric")
    return matrix, item_ids


def triangle_closure(adjacency) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(tau, mask, degree)`` for an undirected adjacency matrix."""
    matrix = adjacency if sparse.issparse(adjacency) else sparse.csr_matrix(np.asarray(adjacency))
    matrix = matrix.tocsr().astype(np.float64)
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("adjacency must be square")
    if (matrix - matrix.T).nnz != 0:
        raise ValueError("adjacency must be symmetric")
    # The frozen graph stores unit counts; only topology matters here.
    binary = matrix.copy()
    binary.data = np.ones_like(binary.data)
    binary.eliminate_zeros()
    degree = np.asarray(binary.sum(axis=1)).ravel()
    # (A^2 * A)_uu / 2 is the number of unordered triangles at u.
    a2 = binary @ binary
    triangle_count = 0.5 * np.asarray(a2.multiply(binary).sum(axis=1)).ravel()
    denominator = degree * (degree - 1.0) / 2.0
    mask = degree >= 2
    tau = np.zeros(len(degree), dtype=np.float64)
    np.divide(triangle_count, denominator, out=tau, where=mask)
    return tau, mask, degree


def tau_stats(tau: np.ndarray, mask: np.ndarray, degree: np.ndarray,
              item_ids: np.ndarray | None = None) -> dict:
    """Report the required distribution and degree-bucket diagnostics."""
    tau = np.asarray(tau, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    degree = np.asarray(degree, dtype=np.int64)
    if item_ids is not None:
        ids = np.asarray(item_ids, dtype=np.int64)
        tau, mask, degree = tau[ids], mask[ids], degree[ids]
    valid = tau[mask]
    quantiles = [0.0, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0]
    buckets = []
    for label, low, high in (("2-5", 2, 5), ("6-10", 6, 10), ("11-20", 11, 20),
                             ("21-50", 21, 50), ("51+", 51, None)):
        selected = mask & (degree >= low)
        if high is not None:
            selected &= degree <= high
        values = tau[selected]
        buckets.append({
            "degree": label,
            "count": int(values.size),
            "mean": float(values.mean()) if values.size else None,
            "std": float(values.std(ddof=0)) if values.size else None,
        })
    return {
        "valid_nodes": int(mask.sum()),
        "masked_nodes": int((~mask).sum()),
        "nonzero_rows": int((valid > 0).sum()),
        "mean": float(valid.mean()) if valid.size else None,
        "std": float(valid.std(ddof=0)) if valid.size else None,
        "quantiles": {str(level): float(np.quantile(valid, level)) if valid.size else None
                      for level in quantiles},
        "degree_buckets": buckets,
    }


def tau_sha256(tau: np.ndarray, mask: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(tau, dtype=np.float64).tobytes())
    digest.update(np.ascontiguousarray(mask, dtype=np.uint8).tobytes())
    return digest.hexdigest()


def bias_sha256(bias, eta: float) -> str:
    array = np.ascontiguousarray(np.asarray(bias.detach().cpu(), dtype=np.float32))
    digest = hashlib.sha256()
    digest.update(str(float(eta)).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def compute_code_bias(model, embeddings, item_ids, tau: np.ndarray,
                      mask: np.ndarray, eta: float, tau_mean: float,
                      sample_size: int | None = None):
    """Compute the detached first-level code bias from the current soft assignment.

    ``pi`` is the public Sinkhorn soft assignment of the first RQ level.  The
    returned vector is zero when eta is zero or when a code has no masked mass.
    """
    import torch

    if eta < 0:
        raise ValueError("eta must be non-negative")
    layer = model.rq.vq_layers[0]
    if layer.bias_epsilon <= 0 or layer.bias_iters <= 0:
        raise ValueError("first-level bias Sinkhorn parameters are not configured")
    ids = torch.as_tensor(item_ids, dtype=torch.long, device=embeddings.device)
    tau_t = torch.as_tensor(np.asarray(tau)[np.asarray(item_ids)], dtype=torch.float32,
                            device=embeddings.device)
    mask_t = torch.as_tensor(np.asarray(mask)[np.asarray(item_ids)], dtype=torch.bool,
                             device=embeddings.device)
    if sample_size is not None and 0 < int(sample_size) < len(ids):
        pick = torch.linspace(0, len(ids) - 1, steps=int(sample_size)).round().long()
        ids = ids[pick]
        tau_t = tau_t[pick]
        mask_t = mask_t[pick]
        embeddings = embeddings[pick]
    with torch.no_grad():
        encoded = model.encoder(embeddings)
        cost = layer._distances(encoded)
        pi = layer.soft_assignment(cost)
    return bias_from_soft(pi, tau_t, mask_t, eta, tau_mean)


def bias_from_soft(pi, tau, mask, eta: float, tau_mean: float):
    """Pure code-side bias from a soft assignment matrix; detached and finite."""
    import torch

    if float(eta) < 0:
        raise ValueError("eta must be non-negative")
    pi = torch.as_tensor(pi)
    tau = torch.as_tensor(tau, dtype=torch.float32, device=pi.device)
    mask = torch.as_tensor(mask, dtype=torch.bool, device=pi.device)
    if pi.ndim != 2 or tau.shape != (pi.shape[0],) or mask.shape != (pi.shape[0],):
        raise ValueError("pi/tau/mask shapes disagree")
    weights = pi * mask.to(pi.dtype).unsqueeze(1)
    mass = weights.sum(dim=0)
    weighted = (weights * tau.unsqueeze(1)).sum(dim=0)
    bias = torch.zeros(pi.shape[1], dtype=torch.float32, device=pi.device)
    positive = mass > 0
    if bool(positive.any()):
        tau_k = weighted[positive] / mass[positive]
        bias[positive] = (float(eta) * (tau_k - float(tau_mean))).to(bias.dtype)
    if not bool(torch.isfinite(bias).all()):
        raise RuntimeError("first-level triangle bias is not finite")
    return bias.detach()
