"""Issue #460: k-core shell roles for the second-level RQ assignment.

Only the frozen 2018 training graph is read.  The role is a per-item scalar used
to build an item-by-code L2 bias; no validation/test interaction is consumed.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.stats import spearmanr

GRAPH_REL = ("assets", "behavior_graph_2018", "undirected.npz")
ITEM_IDS_REL = ("assets", "behavior_graph_2018", "item_ids.npy")
TRAIN_REL = ("results", "stage0_build_parquet_2018", "train.parquet")
GRAPH_SHA256 = "21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b"
ITEM_IDS_SHA256 = "d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d"
TRAIN_SHA256 = "813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790"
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
        missing = required.difference(data.files)
        if missing:
            raise ValueError("undirected graph lacks " + ", ".join(sorted(missing)))
        values = np.asarray(data["data"], dtype=np.float64)
        indices = np.asarray(data["indices"], dtype=np.int64)
        indptr = np.asarray(data["indptr"], dtype=np.int64)
        shape = tuple(int(value) for value in data["shape"])
    ids = np.load(ids_path, allow_pickle=False)
    if ids.shape != (shape[0],) or not np.array_equal(ids, np.arange(shape[0])):
        raise ValueError("item_ids must be the identity 0..N-1 mapping")
    matrix = sparse.csr_matrix((values, indices, indptr), shape=shape)
    if (matrix - matrix.T).nnz != 0:
        raise ValueError("behavior graph is not symmetric")
    return matrix, ids


def core_numbers(adjacency) -> np.ndarray:
    """Exact k-core numbers; degree-0 nodes have core number 0."""
    matrix = adjacency if sparse.issparse(adjacency) else sparse.csr_matrix(np.asarray(adjacency))
    matrix = matrix.tocsr()
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("adjacency must be square")
    if (matrix - matrix.T).nnz != 0:
        raise ValueError("adjacency must be symmetric")
    binary = matrix.copy()
    binary.data = np.ones_like(binary.data)
    binary.eliminate_zeros()
    n = binary.shape[0]
    degree = np.asarray(binary.sum(axis=1)).ravel().astype(np.int64)
    core = np.zeros(n, dtype=np.int64)
    for k in range(1, int(degree.max(initial=0)) + 1):
        alive = np.ones(n, dtype=bool)
        deg = degree.copy()
        while True:
            remove = alive & (deg < k)
            if not bool(remove.any()):
                break
            alive[remove] = False
            for node in np.flatnonzero(remove):
                neighbours = binary.indices[binary.indptr[node]:binary.indptr[node + 1]]
                neighbours = neighbours[alive[neighbours]]
                if neighbours.size:
                    deg[neighbours] -= 1
        if not bool(alive.any()):
            break
        core[alive] = k
    return core


def shell_role(core: np.ndarray, degree: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Degree-normalized shell position and the degree>=2 mask."""
    core = np.asarray(core, dtype=np.float64)
    degree = np.asarray(degree, dtype=np.int64)
    mask = degree >= 2
    denominator = np.maximum(1.0, np.floor(np.sqrt(degree.astype(np.float64))))
    role = np.zeros_like(core, dtype=np.float64)
    role[mask] = core[mask] / denominator[mask]
    return role, mask


def role_stats(core: np.ndarray, role: np.ndarray, mask: np.ndarray,
               degree: np.ndarray, item_ids: np.ndarray | None = None) -> dict:
    core = np.asarray(core, dtype=np.int64)
    role = np.asarray(role, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    degree = np.asarray(degree, dtype=np.int64)
    if item_ids is not None:
        ids = np.asarray(item_ids, dtype=np.int64)
        core, role, mask, degree = core[ids], role[ids], mask[ids], degree[ids]
    valid = role[mask]
    unique, counts = np.unique(core[mask], return_counts=True)
    corr = spearmanr(core[mask], degree[mask]).statistic if valid.size > 1 else None
    buckets = []
    for label, low, high in (("2-5", 2, 5), ("6-10", 6, 10), ("11-20", 11, 20),
                             ("21-50", 21, 50), ("51+", 51, None)):
        selected = mask & (degree >= low)
        if high is not None:
            selected &= degree <= high
        values = role[selected]
        buckets.append({"degree": label, "count": int(values.size),
                        "mean": float(values.mean()) if values.size else None,
                        "std": float(values.std(ddof=0)) if values.size else None})
    return {
        "valid_nodes": int(mask.sum()),
        "masked_nodes": int((~mask).sum()),
        "isolated_nodes": int((degree == 0).sum()),
        "core_values": {str(int(k)): int(v) for k, v in zip(unique, counts)},
        "role_quantiles": {str(q): float(np.quantile(valid, q)) if valid.size else None
                           for q in (0.0, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)},
        "role_mean": float(valid.mean()) if valid.size else None,
        "role_std": float(valid.std(ddof=0)) if valid.size else None,
        "core_degree_spearman": None if corr is None else float(corr),
        "degree_buckets": buckets,
    }


def role_sha256(role: np.ndarray, mask: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(role, dtype=np.float64).tobytes())
    digest.update(np.ascontiguousarray(mask, dtype=np.uint8).tobytes())
    return digest.hexdigest()


def rolebar_probe(role: np.ndarray, degree: np.ndarray, mask: np.ndarray,
                  n_codes: int = 256) -> dict:
    """Deterministic no-training comparison of role vs degree code statistics."""
    n = len(role)
    codes = np.arange(n, dtype=np.int64) % int(n_codes)
    pi = np.zeros((n, n_codes), dtype=np.float64)
    pi[np.arange(n), codes] = 1.0
    weights = pi * np.asarray(mask, dtype=np.float64)[:, None]

    def bars(values):
        mass = weights.sum(axis=0)
        total = (weights * np.asarray(values, dtype=np.float64)[:, None]).sum(axis=0)
        return np.divide(total, mass, out=np.zeros_like(total), where=mass > 0)

    role_bars = bars(role)
    degree_bars = bars(degree)
    return {"rolebar": role_bars.tolist(), "degree_rolebar": degree_bars.tolist(),
            "max_abs_difference": float(np.max(np.abs(role_bars - degree_bars)))}


def role_bias(pi, role, mask, eta: float):
    """Item-by-code bias; zero eta, masked rows and zero-mass codes stay zero."""
    import torch

    if float(eta) < 0:
        raise ValueError("eta must be non-negative")
    pi = torch.as_tensor(pi)
    role = torch.as_tensor(role, dtype=torch.float32, device=pi.device)
    mask = torch.as_tensor(mask, dtype=torch.bool, device=pi.device)
    if pi.ndim != 2 or role.shape != (pi.shape[0],) or mask.shape != (pi.shape[0],):
        raise ValueError("pi/role/mask shapes disagree")
    weights = pi * mask.to(pi.dtype).unsqueeze(1)
    mass = weights.sum(dim=0)
    total = (weights * role.unsqueeze(1)).sum(dim=0)
    rolebar = torch.zeros(pi.shape[1], dtype=pi.dtype, device=pi.device)
    positive = mass > 0
    if bool(positive.any()):
        rolebar[positive] = total[positive] / mass[positive]
    bias = float(eta) * (role.unsqueeze(1) - rolebar.unsqueeze(0)).square()
    bias = bias * mask.to(bias.dtype).unsqueeze(1)
    if not bool(torch.isfinite(bias).all()):
        raise RuntimeError("L2 core-shell bias is not finite")
    return bias.detach()
