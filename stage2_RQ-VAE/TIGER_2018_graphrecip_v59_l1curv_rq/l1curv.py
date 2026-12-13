"""Issue #1141: curvature-weighted L1 prefix partition.

The Phase 1 target is untouched.  The only mechanism change is the L1 hard
assignment: the base argmin partition is refined by a deterministic graph cut
term built from the canonical reciprocal behaviour graph ``A = B .* B.T``.

For the reciprocal graph:

    F_ij      = 4 - d_i - d_j + 3 T_ij
    F_orth    = F_ij - mean{F : (min(d_i,d_j), max(d_i,d_j)) identical}
    Fhat      = F_orth / mean|F_orth|
    z         = (Fhat - mean(Fhat)) / std(Fhat)
    c_ij      = exp(clip(z, -3, 3))

``F_orth`` removes the degree term inside a degree stratum, so ``c`` is not a
degree proxy.  Positive curvature (triangle-like) has a large cut cost; negative
curvature (tree-like) has a small cut cost.  If the curvature is constant (in
particular all ``F_orth = 0``), the cut term is set to zero and the Phase 1 L1
labels are returned bitwise.

The partition objective is::

    E(a) = sum_i ||z_i - C[a_i]||^2
         + eta * sum_{i<j, a_i != a_j} c_ij

with the scale-free deterministic choice::

    eta = mean_i min_k ||z_i - C[k]||^2 / mean_{i<j} c_ij

No scalar is scanned.  The minimiser is approximated by deterministic
Gauss-Seidel ICM sweeps in ascending item order, starting from the Phase 1
argmin partition.  Every accepted move strictly decreases ``E``; ties go to the
smaller code.  A capacity guard keeps the largest Phase 1 L1 bucket as the
upper bound and never empties a non-empty bucket.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy import sparse

GRAPH_REL = ("assets", "behavior_graph_2018", "forward.npz")
GRAPH_SHA256 = "775f99b72897e3b3045d81b31fc0432f5e936da2aec3b1eb67524ba6267ba0fc"
MAX_SWEEPS = 20
CLIP = 3.0
EPS = 1e-12
MIN_REASSIGN_FRACTION = 0.03
MAX_REASSIGN_FRACTION = 0.10
MIN_CUT_REDUCTION = 0.05
ETA_MODE = "mean_nearest_sq / mean_cut_cost"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_graph(path: Path) -> sparse.csr_matrix:
    with np.load(path, allow_pickle=False) as data:
        values = np.asarray(data["data"], dtype=np.float64)
        indices = np.asarray(data["indices"], dtype=np.int64)
        indptr = np.asarray(data["indptr"], dtype=np.int64)
        shape = tuple(int(value) for value in data["shape"])
    if len(shape) != 2 or shape[0] != shape[1]:
        raise ValueError("graph is not square")
    n = shape[0]
    if indptr.shape != (n + 1,) or int(indptr[-1]) != len(indices) or len(indices) != len(values):
        raise ValueError("CSR arrays disagree")
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    graph = sparse.csr_matrix((values, (rows, indices)), shape=(n, n))
    graph.sum_duplicates()
    graph.sort_indices()
    if (graph - graph.T).nnz != 0:
        raise ValueError("graph is not symmetric")
    binary = graph.copy()
    binary.data = np.ones_like(binary.data)
    binary.setdiag(0.0)
    binary.eliminate_zeros()
    return binary.tocsr()


def load_reciprocal_graph(repo_root: Path) -> sparse.csr_matrix:
    """Load the canonical forward graph and return ``A = B .* B.T``."""
    path = Path(repo_root).joinpath(*GRAPH_REL)
    if _sha256(path) != GRAPH_SHA256:
        raise ValueError("canonical forward graph sha256 mismatch")
    import graphrecip as GR

    forward = GR.load_forward(path)
    adjacency = GR.reciprocal_adjacency(forward).astype(np.float64)
    adjacency.sum_duplicates()
    adjacency.data = np.ones_like(adjacency.data)
    adjacency.setdiag(0.0)
    adjacency.eliminate_zeros()
    adjacency.sort_indices()
    if (adjacency - adjacency.T).nnz != 0:
        raise ValueError("reciprocal graph is not symmetric")
    return adjacency.tocsr()


def forman_edges(graph: sparse.csr_matrix, *, normalise: bool = True) -> dict:
    """Return upper-triangular edges with raw/orthogonalised Forman and cut cost."""
    g = sparse.csr_matrix(graph, dtype=np.float64)
    if g.shape[0] != g.shape[1]:
        raise ValueError("graph is not square")
    if (g - g.T).nnz != 0:
        raise ValueError("graph is not symmetric")
    g = g.copy()
    g.setdiag(0.0)
    g.eliminate_zeros()
    g.data = np.ones_like(g.data)
    n = int(g.shape[0])
    degree = np.asarray(g.sum(axis=1)).ravel().astype(np.float64)
    upper = sparse.triu(g, k=1).tocoo()
    rows = np.asarray(upper.row, dtype=np.int64)
    cols = np.asarray(upper.col, dtype=np.int64)
    triangles = np.asarray((g @ g)[rows, cols]).ravel().astype(np.float64) if len(rows) else np.zeros(0)
    curvature = 4.0 - degree[rows] - degree[cols] + 3.0 * triangles
    if len(rows):
        strata = np.stack([np.minimum(degree[rows], degree[cols]),
                           np.maximum(degree[rows], degree[cols])], axis=1).astype(np.int64)
        unique, ids = np.unique(strata, axis=0, return_inverse=True)
        counts = np.bincount(ids, minlength=len(unique)).astype(np.float64)
        means = np.bincount(ids, weights=curvature, minlength=len(unique)) / counts
        orth = curvature - means[ids]
    else:
        strata = np.zeros((0, 2), dtype=np.int64)
        ids = np.zeros(0, dtype=np.int64)
        means = np.zeros(0, dtype=np.float64)
        orth = np.zeros(0, dtype=np.float64)
    if normalise:
        scale = float(np.mean(np.abs(orth))) if len(orth) else 0.0
    else:
        scale = 1.0
    fhat = orth / scale if scale > EPS else np.zeros_like(orth)
    uniform = bool(scale <= EPS or (len(fhat) and float(np.ptp(fhat)) <= EPS))
    if uniform:
        z = np.zeros_like(fhat)
        cut_cost = np.zeros_like(fhat)
        clip_fraction = 0.0
    else:
        spread = float(np.std(fhat))
        if spread <= EPS:
            z = np.zeros_like(fhat)
            cut_cost = np.zeros_like(fhat)
            uniform = True
            clip_fraction = 0.0
        else:
            z = (fhat - float(np.mean(fhat))) / spread
            clipped = np.clip(z, -CLIP, CLIP)
            cut_cost = np.exp(clipped)
            clip_fraction = float(np.mean(np.abs(z) > CLIP))
    rho = None
    if len(rows) >= 3 and not uniform:
        from scipy.stats import spearmanr

        degree_sum = degree[rows] + degree[cols]
        value = float(spearmanr(cut_cost, degree_sum).correlation)
        rho = value if np.isfinite(value) else None
    return {
        "rows": rows,
        "cols": cols,
        "degree": degree,
        "triangles": triangles,
        "curvature": curvature,
        "curvature_orth": orth,
        "strata": strata,
        "stratum_ids": ids,
        "stratum_means": means,
        "scale": scale,
        "fhat": fhat,
        "cut_cost": cut_cost,
        "rho_cut_degree": rho,
        "clip_fraction": clip_fraction,
        "uniform_curvature": uniform,
        "normalise": bool(normalise),
        "n_edges": int(len(rows)),
    }


def assert_degree_orthogonal(edges: dict, limit: float = 0.3) -> None:
    rho = edges.get("rho_cut_degree")
    if rho is not None and abs(float(rho)) > float(limit):
        raise ValueError(f"cut cost is degree-confounded: |rho|={abs(float(rho)):.6f}>{limit}")


def pairwise_sq_distances(latents: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    z = np.asarray(latents, dtype=np.float64)
    c = np.asarray(centroids, dtype=np.float64)
    if z.ndim != 2 or c.ndim != 2 or z.shape[1] != c.shape[1]:
        raise ValueError("latent/centroid shapes disagree")
    return (z * z).sum(1, keepdims=True) - 2.0 * z @ c.T + (c * c).sum(1, keepdims=True).T


def derive_eta(dist2: np.ndarray, cut_cost: np.ndarray, active: np.ndarray | None = None) -> float:
    dist2 = np.asarray(dist2, dtype=np.float64)
    rows = dist2 if active is None else dist2[np.asarray(active, dtype=bool)]
    nearest = np.min(rows, axis=1) if rows.size else np.zeros(0, dtype=np.float64)
    data_scale = float(np.mean(nearest)) if nearest.size else 0.0
    cut_scale = float(np.mean(np.asarray(cut_cost, dtype=np.float64))) if len(cut_cost) else 0.0
    if cut_scale <= 0.0 or data_scale <= 0.0:
        return 0.0
    return data_scale / cut_scale


def cut_value(labels: np.ndarray, edges: dict) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    rows = edges["rows"]
    cols = edges["cols"]
    if len(rows) == 0:
        return 0.0
    crossing = labels[rows] != labels[cols]
    return float(np.sum(edges["cut_cost"][crossing]))


def _neighbours(edges: dict, n: int) -> list[list[tuple[int, float]]]:
    neighbours: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for i, j, cost in zip(edges["rows"].tolist(), edges["cols"].tolist(), edges["cut_cost"].tolist()):
        if cost == 0.0:
            continue
        neighbours[i].append((j, cost))
        neighbours[j].append((i, cost))
    return neighbours


def assign_l1(
    latents: np.ndarray,
    centroids: np.ndarray,
    base_labels: np.ndarray,
    edges: dict,
    *,
    eta: float | None = None,
    max_sweeps: int = MAX_SWEEPS,
    capacity: int | None = None,
    min_count: int = 1,
    active: np.ndarray | None = None,
    gate: bool = False,
    min_reassign_fraction: float = MIN_REASSIGN_FRACTION,
    max_reassign_fraction: float = MAX_REASSIGN_FRACTION,
    min_cut_reduction: float = MIN_CUT_REDUCTION,
) -> dict:
    """Deterministic curvature-cut refinement of the Phase 1 L1 labels.

    ``active`` marks the movable items; inactive items stay at ``base_labels``.
    """
    z = np.asarray(latents, dtype=np.float64)
    c = np.asarray(centroids, dtype=np.float64)
    base = np.asarray(base_labels, dtype=np.int64).copy()
    if z.ndim != 2 or c.ndim != 2 or z.shape[1] != c.shape[1]:
        raise ValueError("latent/centroid shapes disagree")
    if base.shape != (z.shape[0],):
        raise ValueError("base label shape disagrees")
    if np.any(base < 0) or np.any(base >= c.shape[0]):
        raise ValueError("base label outside codebook")
    cut = np.asarray(edges["cut_cost"], dtype=np.float64)
    if len(cut) and (not np.isfinite(cut).all() or np.any(cut < 0.0)):
        raise ValueError("cut cost must be finite and non-negative")
    if active is None:
        active_mask = np.ones(z.shape[0], dtype=bool)
    else:
        active_mask = np.asarray(active, dtype=bool)
        if active_mask.shape != (z.shape[0],):
            raise ValueError("active mask shape disagrees")
    dist2 = pairwise_sq_distances(z, c)
    eta_value = derive_eta(dist2, cut, active_mask) if eta is None else float(eta)
    n = z.shape[0]
    base_counts = np.bincount(base, minlength=c.shape[0])
    cap = int(base_counts.max()) if capacity is None else int(capacity)
    if cap < 1:
        raise ValueError("capacity must be positive")
    zero_flow = bool(eta_value == 0.0 or not np.any(cut))
    if zero_flow:
        return {
            "labels": base,
            "eta": float(eta_value),
            "sweeps": 0,
            "changed": False,
            "raw_changed": False,
            "cut_before": cut_value(base, edges),
            "cut_after": cut_value(base, edges),
            "cut_reduction": 0.0,
            "reassigned_items": 0,
            "reassigned_fraction": 0.0,
            "final_reassigned_items": 0,
            "fallback": "zero_flow",
            "capacity": int(cap),
            "min_count": int(min_count),
            "identity_zero_curvature": True,
        }
    counts = base_counts.astype(np.int64).copy()
    neighbours = _neighbours(edges, n)
    labels = base.copy()
    hits = np.zeros((n, c.shape[0]), dtype=np.float64)
    for i in range(n):
        for j, cost in neighbours[i]:
            hits[i, labels[j]] += cost
    total = hits.sum(axis=1)
    sweeps = 0
    for _ in range(int(max_sweeps)):
        sweeps += 1
        changed = 0
        for i in range(n):
            if not active_mask[i]:
                continue
            old = int(labels[i])
            if counts[old] <= min_count and counts[old] > 0:
                continue
            scores = dist2[i] + eta_value * (total[i] - hits[i])
            best = int(np.argmin(scores))
            if best != old and counts[best] >= cap:
                allowed = np.flatnonzero(counts < cap)
                if allowed.size == 0:
                    continue
                best = int(allowed[np.argmin(scores[allowed])])
            if best == old or scores[best] >= scores[old]:
                continue
            counts[old] -= 1
            counts[best] += 1
            labels[i] = best
            changed += 1
            for j, cost in neighbours[i]:
                hits[j, old] -= cost
                hits[j, best] += cost
        if changed == 0:
            break
    before = cut_value(base, edges)
    after = cut_value(labels, edges)
    reduction = (before - after) / before if before > 0 else 0.0
    moved = labels != base
    reassigned_items = int(moved.sum())
    reassigned_fraction = float(moved[active_mask].sum()) / float(active_mask.sum()) if active_mask.any() else 0.0
    fallback = None
    final = labels
    if gate:
        if reassigned_fraction < float(min_reassign_fraction):
            fallback = "below_min_reassignment"
        elif reassigned_fraction > float(max_reassign_fraction):
            fallback = "reassignment_upper_bound"
        elif reduction < float(min_cut_reduction):
            fallback = "cut_reduction_below_minimum"
        if fallback is not None:
            final = base.copy()
    final_moved = final != base
    return {
        "labels": final,
        "eta": float(eta_value),
        "sweeps": int(sweeps),
        "changed": bool(np.any(final_moved)),
        "raw_changed": bool(reassigned_items > 0),
        "cut_before": before,
        "cut_after": after,
        "cut_reduction": float(reduction),
        "reassigned_items": reassigned_items,
        "reassigned_fraction": reassigned_fraction,
        "final_reassigned_items": int(final_moved.sum()),
        "fallback": fallback,
        "capacity": int(cap),
        "min_count": int(min_count),
        "identity_zero_curvature": False,
    }


def same_code_jaccard(base: np.ndarray, new: np.ndarray, k: int,
                      active: np.ndarray | None = None) -> float:
    base = np.asarray(base, dtype=np.int64)
    new = np.asarray(new, dtype=np.int64)
    if active is not None:
        mask = np.asarray(active, dtype=bool)
        base = base[mask]
        new = new[mask]
    values = []
    for code in range(int(k)):
        a = set(np.flatnonzero(base == code).tolist())
        b = set(np.flatnonzero(new == code).tolist())
        union = a | b
        if union:
            values.append(len(a & b) / len(union))
    return float(np.mean(values)) if values else 0.0


def occupancy(labels: np.ndarray) -> dict:
    counts = np.bincount(np.asarray(labels, dtype=np.int64))
    return {
        "l1_unique": int((counts > 0).sum()),
        "l1_max_bucket": int(counts.max()) if len(counts) else 0,
        "counts": counts.astype(np.int64).tolist(),
    }


def component_stats(graph: sparse.csr_matrix, labels: np.ndarray, base: np.ndarray,
                    active: np.ndarray | None = None) -> dict:
    from scipy.sparse.csgraph import connected_components

    _, comp = connected_components(graph, directed=False)
    sizes = np.bincount(comp)
    moved = np.asarray(labels) != np.asarray(base)
    if active is not None:
        moved &= np.asarray(active, dtype=bool)
    degree = np.asarray(graph.sum(axis=1)).ravel()
    moved_idx = np.flatnonzero(moved)
    if moved_idx.size == 0:
        return {
            "moved_items": 0,
            "moved_mean_degree": None,
            "moved_mean_component_size": None,
            "moved_by_component_size": {},
        }
    comp_sizes = sizes[comp[moved_idx]]
    buckets = {
        "size_1": int(np.sum(comp_sizes == 1)),
        "size_2_9": int(np.sum((comp_sizes >= 2) & (comp_sizes <= 9))),
        "size_10_99": int(np.sum((comp_sizes >= 10) & (comp_sizes <= 99))),
        "size_100_plus": int(np.sum(comp_sizes >= 100)),
    }
    return {
        "moved_items": int(moved_idx.size),
        "moved_mean_degree": float(degree[moved_idx].mean()),
        "moved_mean_component_size": float(comp_sizes.mean()),
        "moved_by_component_size": buckets,
    }


def diagnose(latents, centroids, base_labels, edges, graph, *, eta=None, active=None,
             gate: bool = False) -> dict:
    out = assign_l1(latents, centroids, base_labels, edges, eta=eta, active=active, gate=gate)
    labels = out["labels"]
    k = int(np.asarray(centroids).shape[0])
    moved = labels != np.asarray(base_labels)
    if active is not None:
        moved &= np.asarray(active, dtype=bool)
    return {
        "eta": out["eta"],
        "sweeps": out["sweeps"],
        "identity_zero_curvature": out["identity_zero_curvature"],
        "cut_before": out["cut_before"],
        "cut_after": out["cut_after"],
        "cut_reduction": out["cut_reduction"],
        "reassigned_items": int(moved.sum()),
        "reassigned_fraction": out["reassigned_fraction"],
        "raw_changed": out["raw_changed"],
        "fallback": out["fallback"],
        "same_code_jaccard": same_code_jaccard(base_labels, labels, k, active=active),
        "occupancy": occupancy(labels),
        "capacity": out.get("capacity"),
        "component_stats": component_stats(graph, labels, base_labels, active=active),
        "labels": labels,
    }
