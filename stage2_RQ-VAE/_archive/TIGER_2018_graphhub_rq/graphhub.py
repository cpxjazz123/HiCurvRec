"""Issue #479: parent-group aggregate normalized-cut split of L2 hub codes.

Only the second-level codebook initialization is changed; L1/L3 paths stay baseline.  The frozen 2018
training graph and the baseline KMeans memberships are read once; every split
is a deterministic normalized-cut bipartition of the induced subgraph.  The
training loss, L2/L3 initializers, assignment rules and SID export remain the
baseline paths.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans

SEED = 42
CENTERS = 256
THRESHOLD_MULTIPLIER = 4
MIN_SPLIT_SIZE = 30

TRAIN_SHA256 = "813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790"
ITEMS_SHA256 = "d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d"
GRAPH_SHA256 = "21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b"
GRAPH_DIR = ("assets", "behavior_graph_2018")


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
    verify_input(graph_path, GRAPH_SHA256, "graph")
    verify_input(item_path, ITEMS_SHA256, "item ids")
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


def induced_subgraph(adjacency, nodes) -> sparse.csr_matrix:
    """Return the subgraph induced by graph node indices ``nodes``."""
    adjacency = adjacency.tocsr()
    nodes = np.asarray(nodes, dtype=np.int64)
    if nodes.ndim != 1 or len(nodes) == 0:
        raise ValueError("induced subgraph needs a non-empty node vector")
    if np.any(nodes < 0) or np.any(nodes >= adjacency.shape[0]):
        raise ValueError("induced subgraph node outside the graph")
    if len(np.unique(nodes)) != len(nodes):
        raise ValueError("induced subgraph nodes contain duplicates")
    return adjacency[np.ix_(nodes, nodes)].tocsr()


def _dense_fiedler(subgraph: sparse.csr_matrix) -> np.ndarray:
    a = subgraph.toarray().astype(np.float64)
    degree = a.sum(axis=1)
    inv = np.zeros_like(degree)
    positive = degree > 0
    inv[positive] = 1.0 / np.sqrt(degree[positive])
    laplacian = np.eye(len(a), dtype=np.float64) - (inv[:, None] * a * inv[None, :])
    values, vectors = np.linalg.eigh(laplacian)
    del values
    return np.asarray(vectors[:, 1], dtype=np.float64)


def _sparse_fiedler(subgraph: sparse.csr_matrix) -> np.ndarray:
    a = subgraph.tocsr().astype(np.float64)
    degree = np.asarray(a.sum(axis=1)).ravel()
    inv = np.zeros_like(degree)
    positive = degree > 0
    inv[positive] = 1.0 / np.sqrt(degree[positive])
    scale = sparse.diags(inv, format="csr")
    laplacian = sparse.eye(a.shape[0], format="csr") - scale @ a @ scale
    v0 = np.random.default_rng(SEED).standard_normal(a.shape[0])
    values, vectors = eigsh(laplacian, k=2, which="SM", v0=v0, tol=1e-10, maxiter=10000)
    order = np.argsort(values)
    return np.asarray(vectors[:, order[1]], dtype=np.float64)


def fiedler_vector(subgraph: sparse.csr_matrix) -> np.ndarray:
    """Deterministic second eigenvector of the normalized Laplacian."""
    subgraph = subgraph.tocsr()
    n = subgraph.shape[0]
    if n < 2:
        return np.zeros(n, dtype=np.float64)
    try:
        vector = _dense_fiedler(subgraph) if n <= 512 else _sparse_fiedler(subgraph)
    except Exception:
        if n > 512:
            vector = _dense_fiedler(subgraph)
        else:
            raise
    if not np.isfinite(vector).all():
        raise ValueError("Fiedler vector contains non-finite values")
    pivot = int(np.argmax(np.abs(vector)))
    if vector[pivot] < 0.0:
        vector = -vector
    return vector


def _partition_values(values: np.ndarray, item_ids: np.ndarray):
    """Median split, with a deterministic alternating rule for zero entries."""
    values = np.asarray(values, dtype=np.float64)
    item_ids = np.asarray(item_ids, dtype=np.int64)
    n = len(values)
    nonzero = np.flatnonzero(np.abs(values) > 1e-12)
    zero = np.flatnonzero(np.abs(values) <= 1e-12)
    if len(nonzero) >= 2:
        order = nonzero[np.lexsort((item_ids[nonzero], values[nonzero]))]
        cut = len(order) // 2
        side_a = order[:cut]
        side_b = order[cut:]
    elif len(nonzero) == 1:
        side_a = nonzero.copy()
        side_b = np.empty(0, dtype=np.int64)
    else:
        side_a = np.empty(0, dtype=np.int64)
        side_b = np.empty(0, dtype=np.int64)
    # Isolated (and exactly-zero) rows carry no side information.  Alternate
    # them by item_id, starting on the currently smaller side.
    isolated_sorted = zero[np.argsort(item_ids[zero], kind="stable")]
    for position, node in enumerate(isolated_sorted):
        if len(side_a) <= len(side_b):
            side_a = np.append(side_a, node)
        else:
            side_b = np.append(side_b, node)
    if len(side_a) == 0 or len(side_b) == 0:
        # A connected component can leave only one side; split the ordered
        # vector at the median rather than returning an empty side.
        order = np.lexsort((item_ids, values))
        cut = max(1, n // 2)
        side_a = order[:cut]
        side_b = order[cut:]
    return (np.sort(side_a.astype(np.int64)), np.sort(side_b.astype(np.int64)),
            [int(node) for node in isolated_sorted])


def normalized_cut_partition(subgraph: sparse.csr_matrix) -> dict:
    """Split a connected or disconnected induced subgraph by normalized cut."""
    subgraph = subgraph.tocsr()
    if subgraph.shape[0] != subgraph.shape[1]:
        raise ValueError("normalized cut needs a square subgraph")
    if (subgraph - subgraph.T).nnz != 0:
        raise ValueError("normalized cut needs a symmetric subgraph")
    n = subgraph.shape[0]
    if n < 2:
        return {"feasible": False, "reason": "too_small", "nodes": n}
    edges = int(subgraph.nnz // 2)
    if edges == 0:
        return {"feasible": False, "reason": "no_edges", "nodes": n, "edges": 0}
    n_components, component_labels = connected_components(subgraph, directed=False)
    groups = [np.flatnonzero(component_labels == label) for label in range(n_components)]
    nontrivial = [group for group in groups
                  if len(group) >= 2 and int(subgraph[np.ix_(group, group)].nnz) > 0]
    if n_components == 1:
        vector = fiedler_vector(subgraph)
        side_a, side_b, zero_fiedler = _partition_values(vector, np.arange(n, dtype=np.int64))
        partition_mode = "fiedler"
    elif len(nontrivial) != 1:
        groups.sort(key=lambda nodes: (-len(nodes), int(nodes.min())))
        side_a = np.empty(0, dtype=np.int64)
        side_b = np.empty(0, dtype=np.int64)
        for group in groups:
            if len(side_a) <= len(side_b):
                side_a = np.append(side_a, group)
            else:
                side_b = np.append(side_b, group)
        side_a = np.sort(side_a.astype(np.int64))
        side_b = np.sort(side_b.astype(np.int64))
        zero_fiedler = []
        vector = np.zeros(n, dtype=np.float64)
        partition_mode = "components"
    else:
        core = nontrivial[0]
        core_matrix = subgraph[np.ix_(core, core)].tocsr()
        core_vector = fiedler_vector(core_matrix)
        core_a, core_b, zero_fiedler = _partition_values(
            core_vector, np.arange(len(core), dtype=np.int64))
        side_a = core[core_a]
        side_b = core[core_b]
        rest = np.asarray([node for group in groups if group is not core for node in group],
                          dtype=np.int64)
        rest = rest[np.argsort(rest, kind="stable")]
        for node in rest:
            if len(side_a) <= len(side_b):
                side_a = np.append(side_a, node)
            else:
                side_b = np.append(side_b, node)
        side_a = np.sort(side_a.astype(np.int64))
        side_b = np.sort(side_b.astype(np.int64))
        vector = np.zeros(n, dtype=np.float64)
        vector[core] = core_vector
        partition_mode = "fiedler_core"
    graph_isolated = [int(node) for node in np.flatnonzero(subgraph.getnnz(axis=1) == 0)]
    cross = int(subgraph[side_a][:, side_b].nnz)
    vol_a = float(subgraph[side_a].sum())
    vol_b = float(subgraph[side_b].sum())
    internal_a = int(subgraph[side_a][:, side_a].nnz // 2)
    internal_b = int(subgraph[side_b][:, side_b].nnz // 2)
    ncut = float(cross / vol_a + cross / vol_b) if vol_a > 0 and vol_b > 0 else float("inf")
    return {
        "feasible": True,
        "reason": "ok",
        "nodes": int(n),
        "edges": edges,
        "side_a": [int(node) for node in side_a],
        "side_b": [int(node) for node in side_b],
        "side_a_size": int(len(side_a)),
        "side_b_size": int(len(side_b)),
        "internal_a": internal_a,
        "internal_b": internal_b,
        "cross_edges": cross,
        "vol_a": vol_a,
        "vol_b": vol_b,
        "ncut": ncut,
        "isolated_nodes": graph_isolated,
        "zero_fiedler_nodes": zero_fiedler,
        "partition_mode": partition_mode,
        "n_components": int(n_components),
        "fiedler_min": float(vector.min()),
        "fiedler_max": float(vector.max()),
    }


def threshold_for(n_rows: int, n_clusters: int = CENTERS,
                  multiplier: int = THRESHOLD_MULTIPLIER) -> int:
    if n_rows <= 0 or n_clusters <= 0 or multiplier <= 0:
        raise ValueError("threshold inputs must be positive")
    return int(np.ceil(float(n_rows) / float(n_clusters) * float(multiplier)))


def _centers_sha256(centers: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(centers, dtype=np.float32))
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode())
    digest.update(str(array.dtype).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def global_members(labels: np.ndarray, code: int) -> np.ndarray:
    """All training rows holding a global L2 code, irrespective of L1 parent."""
    labels = np.asarray(labels, dtype=np.int64)
    return np.flatnonzero(labels == int(code))


def hetero_by_code(labels: np.ndarray, l2_labels: np.ndarray,
                    n_clusters: int) -> tuple[np.ndarray, np.ndarray]:
    """Distinct L3 subcodes per L2 member divided by the L2 code size."""
    labels = np.asarray(labels, dtype=np.int64)
    l2_labels = np.asarray(l2_labels, dtype=np.int64)
    if labels.shape != l2_labels.shape or labels.ndim != 1:
        raise ValueError("L1 and L2 label vectors must be one-dimensional and aligned")
    sizes = np.bincount(labels, minlength=n_clusters)
    hetero = np.zeros(n_clusters, dtype=np.float64)
    for code in range(n_clusters):
        members = l2_labels[labels == code]
        if len(members):
            hetero[code] = float(len(np.unique(members))) / float(len(members))
    return hetero, sizes.astype(np.int64)


def triggered_codes(hetero, sizes, *, hetero_threshold: float,
                    min_split_size: int) -> list[int]:
    """Heterogeneity trigger; size is only a minimum feasibility filter."""
    hetero = np.asarray(hetero, dtype=np.float64)
    sizes = np.asarray(sizes, dtype=np.int64)
    return [int(code) for code in range(len(hetero))
            if int(sizes[code]) >= int(min_split_size)
            and float(hetero[code]) >= float(hetero_threshold)]


def structural_pair_scores(labels: np.ndarray, members_by_code: dict[int, np.ndarray],
                           adjacency: sparse.csr_matrix, node_positions: np.ndarray,
                           codes: list[int]) -> dict[tuple[int, int], float]:
    """Cross-edge density x(p,q) for every pair of un-split original codes."""
    labels = np.asarray(labels, dtype=np.int64)
    adjacency = adjacency.tocsr()
    node_code = np.full(adjacency.shape[0], -1, dtype=np.int64)
    for code in codes:
        node_code[np.asarray(node_positions[np.asarray(members_by_code[int(code)])],
                             dtype=np.int64)] = int(code)
    coo = adjacency.tocoo()
    selected = coo.row < coo.col
    counts: dict[tuple[int, int], int] = {}
    for left, right in zip(coo.row[selected].tolist(), coo.col[selected].tolist()):
        a, b = int(node_code[left]), int(node_code[right])
        if a < 0 or b < 0 or a == b:
            continue
        key = (a, b) if a < b else (b, a)
        counts[key] = counts.get(key, 0) + 1
    scores: dict[tuple[int, int], float] = {}
    ordered = sorted(int(code) for code in codes)
    for index, left in enumerate(ordered):
        for right in ordered[index + 1:]:
            denominator = max(1, int(len(members_by_code[left]))
                              * int(len(members_by_code[right])))
            scores[(left, right)] = float(counts.get((left, right), 0)) / float(denominator)
    del labels
    return scores


def select_structural_pairs(pair_scores: dict[tuple[int, int], float],
                             needed: int) -> list[tuple[int, int, float]]:
    """Greedily choose disjoint maximum-cross-density un-split pairs."""
    ordered = sorted(((float(score), int(pair[0]), int(pair[1]))
                      for pair, score in pair_scores.items()),
                     key=lambda item: (-item[0], item[1], item[2]))
    chosen = []
    used: set[int] = set()
    for score, left, right in ordered:
        if len(chosen) >= int(needed):
            break
        if left in used or right in used:
            continue
        chosen.append((left, right, score))
        used.update((left, right))
    return chosen


def partition_ncut(subgraph: sparse.csr_matrix, side_a, side_b) -> tuple[int, float]:
    """Cross edges and normalized-cut value for an already chosen partition."""
    subgraph = subgraph.tocsr()
    a = np.asarray(side_a, dtype=np.int64)
    b = np.asarray(side_b, dtype=np.int64)
    cross = int(subgraph[a][:, b].nnz)
    vol_a = float(subgraph[a].sum())
    vol_b = float(subgraph[b].sum())
    value = float(cross / vol_a + cross / vol_b) if vol_a > 0 and vol_b > 0 else float("inf")
    return cross, value


def parent_group_graph(l1_labels: np.ndarray, members: np.ndarray,
                       adjacency: sparse.csr_matrix, node_positions: np.ndarray):
    """Aggregate L2 members into L1-parent groups and count inter-group edges."""
    l1_labels = np.asarray(l1_labels, dtype=np.int64)
    members = np.asarray(members, dtype=np.int64)
    parent_values = l1_labels[members]
    parents = np.unique(parent_values)
    groups = {int(parent): members[parent_values == parent] for parent in parents}
    group_index = {parent: index for index, parent in enumerate(parents)}
    node_group = np.full(adjacency.shape[0], -1, dtype=np.int64)
    for parent, subset in groups.items():
        node_group[np.asarray(node_positions[subset], dtype=np.int64)] = group_index[parent]
    coo = adjacency.tocoo()
    selected = coo.row < coo.col
    counts = np.zeros((len(parents), len(parents)), dtype=np.float64)
    for left, right in zip(coo.row[selected].tolist(), coo.col[selected].tolist()):
        a, b = int(node_group[left]), int(node_group[right])
        if a < 0 or b < 0 or a == b:
            continue
        counts[a, b] += 1.0
        counts[b, a] += 1.0
    aggregate = sparse.csr_matrix(counts)
    return groups, parents, aggregate, counts


def build_second_level_centers(encoded: np.ndarray, l1_labels: np.ndarray,
                              train_item_ids: np.ndarray,
                              adjacency: sparse.csr_matrix, graph_item_ids: np.ndarray,
                              *, n_clusters: int = CENTERS, threshold: int | None = None,
                              threshold_multiplier: int = THRESHOLD_MULTIPLIER,
                              hetero_threshold: float | None = None,
                              min_split_size: int = MIN_SPLIT_SIZE,
                              seed: int = SEED):
    """Return exactly ``n_clusters`` L2 centers plus a parent-split receipt."""
    encoded = np.asarray(encoded)
    l1_labels = np.asarray(l1_labels, dtype=np.int64)
    train_item_ids = np.asarray(train_item_ids, dtype=np.int64)
    graph_item_ids = np.asarray(graph_item_ids, dtype=np.int64)
    adjacency = adjacency.tocsr()
    if encoded.ndim != 2 or len(encoded) != len(train_item_ids) or len(l1_labels) != len(encoded):
        raise ValueError("encoded rows, train ids and L1 labels disagree")
    if not np.isfinite(encoded).all():
        raise ValueError("encoded features contain non-finite values")
    if adjacency.shape[0] != len(graph_item_ids) or adjacency.shape[1] != len(graph_item_ids):
        raise ValueError("graph and item ids disagree")
    if len(np.unique(graph_item_ids)) != len(graph_item_ids):
        raise ValueError("graph item ids are not unique")
    item_to_node = {int(item): index for index, item in enumerate(graph_item_ids)}
    missing = [int(item) for item in train_item_ids if int(item) not in item_to_node]
    if missing:
        raise ValueError("training item ids are missing from the graph: " + repr(missing[:5]))
    node_positions = np.asarray([item_to_node[int(item)] for item in train_item_ids], dtype=np.int64)
    n_clusters = int(n_clusters)
    if n_clusters <= 0 or len(encoded) < n_clusters:
        raise ValueError("n_clusters must be positive and no larger than the sample count")
    if threshold is None:
        threshold = threshold_for(len(encoded), n_clusters, threshold_multiplier)
    threshold = int(threshold)
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    min_split_size = int(min_split_size)
    if min_split_size <= 0:
        raise ValueError("min_split_size must be positive")

    kmeans = KMeans(n_clusters=n_clusters, n_init="auto", random_state=int(seed)).fit(encoded)
    labels = np.asarray(kmeans.labels_, dtype=np.int64)
    baseline_centers = np.asarray(kmeans.cluster_centers_, dtype=np.float32)
    original = np.stack([
        np.asarray(encoded[labels == code], dtype=np.float64).mean(axis=0)
        if np.any(labels == code) else baseline_centers[code]
        for code in range(n_clusters)
    ]).astype(np.float32)
    residual = encoded - original[labels]
    l3 = KMeans(n_clusters=n_clusters, n_init="auto", random_state=int(seed)).fit(residual)
    hetero, sizes = hetero_by_code(labels, np.asarray(l3.labels_, dtype=np.int64), n_clusters)
    if hetero_threshold is None:
        hetero_threshold = float(np.median(hetero))
    hetero_threshold = float(hetero_threshold)
    size_triggered = [int(code) for code in range(n_clusters) if int(sizes[code]) >= threshold]
    hetero_triggered = triggered_codes(
        hetero, sizes, hetero_threshold=hetero_threshold, min_split_size=min_split_size)
    members_by_code = {int(code): global_members(labels, code) for code in range(n_clusters)}
    parent_span = np.zeros(n_clusters, dtype=np.int64)
    for code in range(n_clusters):
        parent_span[code] = int(len(np.unique(l1_labels[members_by_code[code]]))) if len(members_by_code[code]) else 0
    eligible = [code for code in hetero_triggered if parent_span[code] >= 2]
    skipped_trigger = [code for code in hetero_triggered if parent_span[code] < 2]
    entries: list[dict] = []
    split_details: list[dict] = []
    unsplittable: list[dict] = []
    fallback: list[dict] = []
    for code in range(n_clusters):
        members = members_by_code[code]
        count = int(len(members))
        original_center = original[code].copy()
        if code not in eligible:
            entries.append({"center": original_center, "weight": count,
                            "split_id": None, "source": code, "members": members})
            continue
        groups, parents, aggregate, counts = parent_group_graph(
            l1_labels, members, adjacency, node_positions)
        part = normalized_cut_partition(aggregate) if aggregate.nnz else {
            "feasible": False, "reason": "no_edges", "nodes": len(parents),
            "edges": 0}
        if part["feasible"]:
            side_a_groups = np.asarray(part["side_a"], dtype=np.int64)
            side_b_groups = np.asarray(part["side_b"], dtype=np.int64)
            left = np.concatenate([groups[int(parents[index])] for index in side_a_groups])
            right = np.concatenate([groups[int(parents[index])] for index in side_b_groups])
            mode = "parent_aggregate_" + str(part["partition_mode"])
            projected = float(aggregate.nnz / max(1, len(parents) * (len(parents) - 1)))
            split_record = {
                "code": code, "size": count, "hetero": float(hetero[code]),
                "parent_span": int(len(parents)),
                "parent_groups": [int(parent) for parent in parents],
                "parent_edges": int(aggregate.nnz // 2),
                "parent_ncut": float(part["ncut"]),
                "edges": int(part["edges"]),
                "side_a_size": int(len(left)), "side_b_size": int(len(right)),
                "internal_a": int(part["internal_a"]), "internal_b": int(part["internal_b"]),
                "cross_edges": int(part["cross_edges"]), "ncut": float(part["ncut"]),
                "isolated_nodes": part["isolated_nodes"],
                "zero_fiedler_nodes": part["zero_fiedler_nodes"],
                "partition_mode": mode,
                "projected_edge_density": projected,
                "n_components": part["n_components"],
                "fiedler_min": part["fiedler_min"], "fiedler_max": part["fiedler_max"],
            }
        else:
            # No inter-parent edges: use the #478 deterministic member-residual
            # fallback and keep the parent-span metadata.
            fb = KMeans(n_clusters=2, n_init=10, random_state=int(seed)).fit(encoded[members]).labels_
            left = members[fb == 0]
            right = members[fb == 1]
            mode = "structureless_kmeans"
            split_record = {
                "code": code, "size": count, "hetero": float(hetero[code]),
                "parent_span": int(len(parents)),
                "parent_groups": [int(parent) for parent in parents],
                "parent_edges": 0, "parent_ncut": 0.0,
                "edges": 0, "side_a_size": int(len(left)), "side_b_size": int(len(right)),
                "internal_a": 0, "internal_b": 0, "cross_edges": 0, "ncut": 0.0,
                "isolated_nodes": [], "zero_fiedler_nodes": [],
                "partition_mode": mode, "projected_edge_density": 0.0,
                "n_components": 0, "fiedler_min": 0.0, "fiedler_max": 0.0,
            }
        if len(left) == 0 or len(right) == 0:
            unsplittable.append({"code": code, "size": count,
                                 "hetero": float(hetero[code]),
                                 "reason": "empty_parent_side"})
            entries.append({"center": original_center, "weight": count,
                            "split_id": None, "source": code, "members": members})
            continue
        center_a = np.mean(encoded[left], axis=0).astype(np.float32)
        center_b = np.mean(encoded[right], axis=0).astype(np.float32)
        if float(np.linalg.norm((center_a - center_b).astype(np.float64))) <= 1e-12:
            fallback.append({"code": code, "size": count,
                             "hetero": float(hetero[code]),
                             "reason": "coincident_split_centers"})
            entries.append({"center": original_center, "weight": count,
                            "split_id": None, "source": code, "members": members})
            continue
        split_details.append(split_record)
        entries.append({"center": center_a, "weight": int(len(left)),
                        "split_id": code, "source": code, "members": left})
        entries.append({"center": center_b, "weight": int(len(right)),
                        "split_id": code, "source": code, "members": right})

    split_only_centers = int(len(entries))
    split_codes = {int(item["code"]) for item in split_details}
    unsplit_codes = [code for code in range(n_clusters) if code not in split_codes]
    pair_scores = structural_pair_scores(
        labels, members_by_code, adjacency, node_positions, unsplit_codes)
    merge_needed = max(0, len(entries) - n_clusters)
    selected_merges = select_structural_pairs(pair_scores, merge_needed)
    if len(selected_merges) < merge_needed:
        raise RuntimeError("not enough structural un-split pairs to conserve 256 centers")
    merge_only_centers = n_clusters - len(selected_merges)
    merged: list[dict] = []
    for left_code, right_code, score in selected_merges:
        left_index = next(i for i, entry in enumerate(entries)
                          if entry["source"] == left_code and entry["split_id"] is None)
        right_index = next(i for i, entry in enumerate(entries)
                           if entry["source"] == right_code and entry["split_id"] is None)
        left, right = entries[left_index], entries[right_index]
        weight = int(left["weight"] + right["weight"])
        center = ((left["center"].astype(np.float64) * left["weight"]
                   + right["center"].astype(np.float64) * right["weight"])
                  / max(1, weight)).astype(np.float32)
        union_members = np.concatenate([left["members"], right["members"]])
        subgraph = induced_subgraph(adjacency, node_positions[union_members])
        side_a = np.arange(len(left["members"]), dtype=np.int64)
        side_b = np.arange(len(left["members"]), len(union_members), dtype=np.int64)
        ncut_before = float(partition_ncut(subgraph, side_a, side_b)[1])
        merged.append({
            "left": int(left_index), "right": int(right_index),
            "sources": [int(left_code), int(right_code)],
            "x": score, "sizes": [int(left["weight"]), int(right["weight"])],
            "ncut_before": ncut_before, "ncut_after": 0.0,
            "ncut_delta": -ncut_before, "weight": weight,
            "center": [float(value) for value in center],
        })
        entries[left_index] = {"center": center, "weight": weight, "split_id": None,
                               "source": left["source"], "members": union_members}
        entries.pop(right_index)
    if len(entries) != n_clusters:
        raise RuntimeError(f"second-level center count is {len(entries)}, expected {n_clusters}")
    centers = np.stack([entry["center"] for entry in entries]).astype(np.float32)
    if not np.isfinite(centers).all():
        raise ValueError("second-level centers contain non-finite values")
    perturbed: list[int] = []
    for index in range(1, len(centers)):
        attempts = 0
        while any(float(np.linalg.norm((centers[index] - centers[other]).astype(np.float64))) <= 1e-9
                  for other in range(index)):
            scale = max(1.0, float(np.abs(centers[index]).max())) * 1e-5
            centers[index, index % centers.shape[1]] += scale
            perturbed.append(index)
            attempts += 1
            if attempts > 8:
                raise RuntimeError("could not make second-level centers distinct")
    pair_distances = [float(np.linalg.norm((centers[i] - centers[j]).astype(np.float64)))
                      for i in range(len(centers)) for j in range(i + 1, len(centers))]
    min_center_distance = min(pair_distances) if pair_distances else float("inf")
    duplicate_pairs = int(sum(distance <= 1e-9 for distance in pair_distances))
    mode = "parent_aggregate" if split_details else "zero_structure"
    if not split_details:
        centers = baseline_centers.copy()
    fiedler_splits = [item for item in split_details
                      if item["partition_mode"].startswith("parent_aggregate_")]
    structureless_splits = [item for item in split_details
                            if item["partition_mode"] == "structureless_kmeans"]
    eligible_members = int(sum(sizes[code] for code in eligible))
    fiedler_members = int(sum(item["size"] for item in fiedler_splits))
    structureless_members = int(sum(item["size"] for item in structureless_splits))
    skipped_members = int(sum(item["size"] for item in unsplittable))
    receipt = {
        "schema": "genrec.issue479.graphhub_init/1",
        "fix_issue": 479,
        "mode": mode,
        "trigger_rule": "L3 hetero >= median and L2 size >= min_split_size and parent_span >= 2",
        "fallback_rule": "parent_edges==0 -> structureless_kmeans KMeans(2,n_init=10,seed42)",
        "seed": int(seed), "n_clusters": n_clusters, "threshold": threshold,
        "threshold_multiplier": int(threshold_multiplier),
        "hetero_threshold": hetero_threshold, "min_split_size": min_split_size,
        "rows": int(len(encoded)),
        "graph_sha256": GRAPH_SHA256, "item_ids_sha256": ITEMS_SHA256,
        "train_sha256": TRAIN_SHA256,
        "hetero": [float(value) for value in hetero],
        "sizes": [int(value) for value in sizes],
        "parent_span": [int(value) for value in parent_span],
        "size_triggered": size_triggered,
        "hetero_triggered": hetero_triggered,
        "eligible": eligible,
        "skipped_trigger_no_parent_span": skipped_trigger,
        "eligible_members": eligible_members,
        "partition_coverage": {
            "eligible": len(eligible), "fiedler": len(fiedler_splits),
            "structureless_kmeans": len(structureless_splits),
            "skipped": len(unsplittable),
            "sum": len(fiedler_splits) + len(structureless_splits) + len(unsplittable),
            "eligible_members": eligible_members,
            "fiedler_members": fiedler_members,
            "structureless_members": structureless_members,
            "skipped_members": skipped_members,
            "member_sum": fiedler_members + structureless_members + skipped_members,
        },
        "splits": len(split_details), "split_details": split_details,
        "split_only": {"centers": split_only_centers, "splits": len(split_details)},
        "merge_only": {"centers": merge_only_centers, "merges": len(selected_merges)},
        "both": {"centers": int(len(centers)), "splits": len(split_details),
                 "merges": len(selected_merges)},
        "unsplittable": unsplittable, "fallback": fallback, "merged": merged,
        "perturbed_centers": sorted(set(perturbed)),
        "actual_centers": int(len(centers)),
        "min_center_distance": min_center_distance, "duplicate_pairs": duplicate_pairs,
        "centers_sha256": _centers_sha256(centers),
    }
    return centers, receipt
