"""Issue #1144: v59c aligned signed exact pair-swap L1 refinement.

Phase 1 target and Phase 1 L2/L3 tokens are untouched.  The only mechanism is
the L1 hard prefix:

* dimension-normalized degree-orthogonalized Forman curvature::

      F_ij   = 4 - d_i - d_j + 3 T_ij
      F_orth = F_ij - mean{F : (min d_i,d_j, max d_i,d_j) identical}
      Fhat   = F_orth / mean|F_orth|
      z_ij   = (Fhat_ij - mean(Fhat)) / std(Fhat)
      c_ij   = exp(clip(z_ij, -3, 3))

  Constant curvature (including all-zero) gives ``c=0`` and returns Phase 1
  bitwise.

* independent cost model: KMeans with ``K=256`` is fit on the encoder latents
  of the early item split only; the disjoint late split is evaluated.  The
  Phase 1 L1 buckets are never used to build centroids.

* exact solver: one lexicographic pass over graph edges.  A swap between two
  different buckets is accepted only when the objective strictly decreases;
  each item moves at most once.  There are no multi-sweep rounds and no capacity
  parameter.  Pair swaps preserve every bucket count.

* objective::

      E(a) = sum_i ||z_i - C[a_i]||^2
           + eta * sum_{i<j, a_i != a_j} c_ij
      eta  = median |nonzero swap delta_dist| / median |nonzero swap delta_cut|

The production gate falls back to Phase 1 when the reassigned fraction is
outside ``[0.03, 0.10]``; the offline diagnostic applies the full pre-registered
window (advantage and permutation p-value).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy import sparse

GRAPH_REL = ("assets", "behavior_graph_2018", "forward.npz")
GRAPH_SHA256 = "775f99b72897e3b3045d81b31fc0432f5e936da2aec3b1eb67524ba6267ba0fc"
K = 256
SEED = 42
CLIP = 3.0
EPS = 1e-12
MIN_REASSIGN = 0.03
MAX_REASSIGN = 0.10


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
    graph.sum_duplicates(); graph.sort_indices()
    if (graph - graph.T).nnz != 0:
        raise ValueError("graph is not symmetric")
    binary = graph.copy(); binary.data = np.ones_like(binary.data)
    binary.setdiag(0.0); binary.eliminate_zeros()
    return binary.tocsr()


def load_reciprocal_graph(repo_root: Path) -> sparse.csr_matrix:
    path = Path(repo_root).joinpath(*GRAPH_REL)
    if _sha256(path) != GRAPH_SHA256:
        raise ValueError("canonical forward graph sha256 mismatch")
    import graphrecip as GR

    forward = GR.load_forward(path)
    adjacency = GR.reciprocal_adjacency(forward).astype(np.float64)
    adjacency.sum_duplicates(); adjacency.data = np.ones_like(adjacency.data)
    adjacency.setdiag(0.0); adjacency.eliminate_zeros(); adjacency.sort_indices()
    if (adjacency - adjacency.T).nnz != 0:
        raise ValueError("reciprocal graph is not symmetric")
    return adjacency.tocsr()


def forman_edges(graph: sparse.csr_matrix) -> dict:
    """F=4-d_i-d_j+3T, residualized by degree stratum; signed c=exp(clip(z))."""
    g = sparse.csr_matrix(graph, dtype=np.float64)
    if g.shape[0] != g.shape[1] or (g - g.T).nnz != 0:
        raise ValueError("graph must be square and symmetric")
    g = g.copy(); g.setdiag(0.0); g.eliminate_zeros()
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
        orth = np.zeros(0, dtype=np.float64)
    scale = float(np.mean(np.abs(orth))) if len(orth) else 0.0
    fhat = orth / scale if scale > EPS else np.zeros_like(orth)
    uniform = bool(scale <= EPS or (len(fhat) and float(np.ptp(fhat)) <= EPS))
    if uniform:
        cut_cost = np.zeros_like(fhat)
        rho = None
        clip_fraction = 0.0
    else:
        spread = float(np.std(fhat))
        if spread <= EPS:
            uniform = True
            cut_cost = np.zeros_like(fhat)
            rho = None
            clip_fraction = 0.0
        else:
            z = (fhat - float(np.mean(fhat))) / spread
            cut_cost = np.exp(np.clip(z, -CLIP, CLIP))
            from scipy.stats import spearmanr

            degree_sum = degree[rows] + degree[cols]
            value = float(spearmanr(cut_cost, degree_sum).correlation)
            rho = value if np.isfinite(value) else None
            clip_fraction = float(np.mean(np.abs(z) > CLIP))
    return {
        "rows": rows, "cols": cols, "degree": degree,
        "triangles": triangles, "curvature": curvature, "curvature_orth": orth,
        "strata": strata, "stratum_ids": ids, "scale": scale, "fhat": fhat,
        "cut_cost": cut_cost, "rho_cut_degree": rho,
        "clip_fraction": clip_fraction, "uniform_curvature": uniform,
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


def fit_centers(latents: np.ndarray, fit_mask: np.ndarray, *, k: int = K, seed: int = SEED) -> np.ndarray:
    """Fit KMeans on the early items only; Phase 1 buckets are never consulted."""
    z = np.asarray(latents, dtype=np.float64)
    mask = np.asarray(fit_mask, dtype=bool)
    if z.ndim != 2 or mask.shape != (z.shape[0],):
        raise ValueError("fit mask shape disagrees")
    if int(mask.sum()) < k:
        raise ValueError("fit split has fewer items than centroids")
    from sklearn.cluster import KMeans

    model = KMeans(n_clusters=int(k), n_init=1, max_iter=300, random_state=int(seed))
    model.fit(z[mask])
    centers = np.asarray(model.cluster_centers_, dtype=np.float64)
    if centers.shape != (int(k), z.shape[1]) or not np.isfinite(centers).all():
        raise ValueError("invalid independent centroids")
    return centers


def align_centers(independent: np.ndarray, phase_centers: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Map independent KMeans centers onto Phase 1 L1 codebook indices."""
    independent = np.asarray(independent, dtype=np.float64)
    phase = np.asarray(phase_centers, dtype=np.float64)
    if independent.shape != phase.shape or independent.ndim != 2:
        raise ValueError("independent/phase center shapes disagree")
    from scipy.optimize import linear_sum_assignment

    cost = pairwise_sq_distances(independent, phase)
    rows, cols = linear_sum_assignment(cost)
    aligned = np.empty_like(phase)
    aligned[cols] = independent[rows]
    return aligned, [int(value) for value in cols]


def early_split(first_seen: np.ndarray, valid: np.ndarray, *, k: int = K) -> tuple[np.ndarray, np.ndarray, str]:
    """First half of valid items by first train occurrence (ties by item id)."""
    first = np.asarray(first_seen, dtype=np.int64)
    mask = np.asarray(valid, dtype=bool)
    if first.shape != mask.shape:
        raise ValueError("first_seen/valid shape disagree")
    idx = np.flatnonzero(mask)
    if idx.size < 2 * int(k):
        raise ValueError("too few valid items for a 256/256 split")
    order = idx[np.lexsort((idx, first[idx]))]
    half = order.size // 2
    fit = np.zeros(first.shape, dtype=bool)
    evaluate = np.zeros(first.shape, dtype=bool)
    fit[order[:half]] = True
    evaluate[order[half:]] = True
    if np.any(fit & evaluate) or not np.any(fit) or not np.any(evaluate):
        raise ValueError("early split is not disjoint")
    digest = hashlib.sha256(np.asarray(order[:half], dtype=np.int64).tobytes()).hexdigest()
    return fit, evaluate, digest


def derive_eta(cost: np.ndarray, base_labels: np.ndarray, edges: dict,
               eval_mask: np.ndarray) -> tuple[float, dict]:
    """Median nonzero swap delta_dist / median nonzero swap delta_cut."""
    cost = np.asarray(cost, dtype=np.float64)
    labels = np.asarray(base_labels, dtype=np.int64)
    mask = np.asarray(eval_mask, dtype=bool)
    neighbours = _neighbours(edges, cost.shape[0])
    dds, dcs = [], []
    for i, j in zip(edges["rows"].tolist(), edges["cols"].tolist()):
        if not mask[i] or not mask[j]:
            continue
        a, b = int(labels[i]), int(labels[j])
        if a == b:
            continue
        dd, dc = _swap_delta(i, j, labels, neighbours, cost)
        if abs(dd) > EPS:
            dds.append(abs(dd))
        if abs(dc) > EPS:
            dcs.append(abs(dc))
    if not dds or not dcs:
        return 0.0, {"dd_samples": len(dds), "dcut_samples": len(dcs),
                     "dd_median": None, "dcut_median": None}
    dd_med = float(np.median(dds)); dc_med = float(np.median(dcs))
    eta = dd_med / dc_med if dc_med > 0.0 else 0.0
    return float(eta), {"dd_samples": len(dds), "dcut_samples": len(dcs),
                        "dd_median": dd_med, "dcut_median": dc_med}


def cut_value(labels: np.ndarray, edges: dict) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    rows, cols = edges["rows"], edges["cols"]
    if len(rows) == 0:
        return 0.0
    return float(np.sum(edges["cut_cost"][labels[rows] != labels[cols]]))


def _neighbours(edges: dict, n: int) -> list[list[tuple[int, float]]]:
    neighbours: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for i, j, value in zip(edges["rows"].tolist(), edges["cols"].tolist(), edges["cut_cost"].tolist()):
        if value == 0.0:
            continue
        neighbours[i].append((j, value)); neighbours[j].append((i, value))
    return neighbours


def _swap_delta(i: int, j: int, labels: np.ndarray, neighbours: list[list[tuple[int, float]]],
                cost: np.ndarray) -> tuple[float, float]:
    a, b = int(labels[i]), int(labels[j])
    delta_dist = cost[i, b] + cost[j, a] - cost[i, a] - cost[j, b]
    delta_cut = 0.0
    for u, value in neighbours[i]:
        if u == j:
            continue
        if labels[u] == a:
            delta_cut += value
        elif labels[u] == b:
            delta_cut -= value
    for v, value in neighbours[j]:
        if v == i:
            continue
        if labels[v] == b:
            delta_cut += value
        elif labels[v] == a:
            delta_cut -= value
    return float(delta_dist), float(delta_cut)


def pair_swap(cost: np.ndarray, base_labels: np.ndarray, edges: dict, *,
              eta: float, eval_mask: np.ndarray, gate: bool = False,
              min_reassign: float = MIN_REASSIGN, max_reassign: float = MAX_REASSIGN) -> dict:
    """One lexicographic pair-swap pass; each item moves at most once."""
    cost = np.asarray(cost, dtype=np.float64)
    base = np.asarray(base_labels, dtype=np.int64).copy()
    mask = np.asarray(eval_mask, dtype=bool)
    if cost.ndim != 2 or base.shape != (cost.shape[0],) or mask.shape != base.shape:
        raise ValueError("cost/label/mask shape disagree")
    if np.any(base < 0) or np.any(base >= cost.shape[1]):
        raise ValueError("base label outside codebook")
    cut = np.asarray(edges["cut_cost"], dtype=np.float64)
    if len(cut) and (not np.isfinite(cut).all() or np.any(cut < 0.0)):
        raise ValueError("cut cost must be finite and non-negative")
    before = cut_value(base, edges)
    if eta <= 0.0 or not np.any(cut):
        return {"labels": base, "eta": float(eta), "passes": 0, "changed": False,
                "cut_before": before, "cut_after": before, "cut_reduction": 0.0,
                "reassigned_items": 0, "reassigned_fraction": 0.0,
                "fallback": "zero_flow", "moved_items": 0}
    neighbours = _neighbours(edges, cost.shape[0])
    labels = base.copy()
    moved = np.zeros(cost.shape[0], dtype=bool)
    scale = max(float(np.abs(cost[mask, base[mask]]).mean()) if mask.any() else 0.0,
                abs(float(eta)) * float(cut.mean()) if len(cut) else 0.0, 1.0)
    tol = 1e-12 * scale
    swaps = 0
    for i, j in zip(edges["rows"].tolist(), edges["cols"].tolist()):
        if not mask[i] or not mask[j] or moved[i] or moved[j]:
            continue
        a, b = int(labels[i]), int(labels[j])
        if a == b:
            continue
        delta_dist, delta_cut = _swap_delta(i, j, labels, neighbours, cost)
        if delta_dist + eta * delta_cut < -tol:
            labels[i], labels[j] = b, a
            moved[i] = moved[j] = True
            swaps += 1
    after = cut_value(labels, edges)
    reduction = (before - after) / before if before > 0 else 0.0
    reassigned_items = int(moved.sum())
    fraction = float(moved[mask].sum()) / float(mask.sum()) if mask.any() else 0.0
    fallback = None
    final = labels
    if gate:
        if fraction < float(min_reassign):
            fallback = "below_min_reassignment"
        elif fraction > float(max_reassign):
            fallback = "reassignment_upper_bound"
        if fallback is not None:
            final = base.copy()
    return {"labels": final, "eta": float(eta), "passes": 1,
            "changed": bool(np.any(final != base)), "cut_before": before,
            "cut_after": after, "cut_reduction": float(reduction),
            "reassigned_items": reassigned_items, "reassigned_fraction": fraction,
            "fallback": fallback, "moved_items": reassigned_items}


def first_seen_from_frame(frame, n_items: int) -> np.ndarray:
    """First train row index in which each item appears (target or history)."""
    first = np.full(int(n_items), np.iinfo(np.int64).max, dtype=np.int64)
    histories = frame["seen_history"].to_numpy()
    targets = frame["target"].to_numpy()
    for row, (history, target) in enumerate(zip(histories, targets)):
        if history is not None:
            for item in history:
                value = int(item)
                if value < first.size and row < first[value]:
                    first[value] = row
        value = int(target)
        if value < first.size and row < first[value]:
            first[value] = row
    return first


def replace_l1(tokens: np.ndarray, labels: np.ndarray) -> np.ndarray:
    out = np.asarray(tokens).copy()
    if out.ndim != 2 or out.shape[0] != len(labels):
        raise ValueError("token/label shape disagree")
    out[:, 0] = np.asarray(labels, dtype=np.int64)
    return out


def diagnose(cost: np.ndarray, base_labels: np.ndarray, edges: dict, eval_mask: np.ndarray,
             *, eta: float, gate: bool = False) -> dict:
    out = pair_swap(cost, base_labels, edges, eta=eta, eval_mask=eval_mask, gate=gate)
    labels = out["labels"]
    moved = labels != np.asarray(base_labels)
    moved &= np.asarray(eval_mask, dtype=bool)
    return {**{k: v for k, v in out.items() if k != "labels"},
            "labels": labels, "moved_mask": moved,
            "same_code_jaccard": None}
