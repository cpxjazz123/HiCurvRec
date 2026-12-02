"""Issue #471: normalized-cut split of overloaded first-level L1 codes.

Only the first-level codebook initialization is changed.  The frozen 2018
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
    if edges * 4 < n:
        return {"feasible": False, "reason": "low_edges", "nodes": n, "edges": edges}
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


def build_first_level_centers(encoded: np.ndarray, train_item_ids: np.ndarray,
                              adjacency: sparse.csr_matrix, graph_item_ids: np.ndarray,
                              *, n_clusters: int = CENTERS, threshold: int | None = None,
                              threshold_multiplier: int = THRESHOLD_MULTIPLIER,
                              seed: int = SEED):
    """Return exactly ``n_clusters`` first-level centers plus a JSON receipt."""
    encoded = np.asarray(encoded)
    train_item_ids = np.asarray(train_item_ids, dtype=np.int64)
    graph_item_ids = np.asarray(graph_item_ids, dtype=np.int64)
    adjacency = adjacency.tocsr()
    if encoded.ndim != 2 or len(encoded) != len(train_item_ids):
        raise ValueError("encoded rows and train item ids disagree")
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

    kmeans = KMeans(n_clusters=n_clusters, n_init="auto", random_state=int(seed)).fit(encoded)
    labels = np.asarray(kmeans.labels_, dtype=np.int64)
    original = np.asarray(kmeans.cluster_centers_, dtype=np.float32)
    entries: list[dict] = []
    split_details: list[dict] = []
    unsplittable: list[dict] = []
    fallback: list[dict] = []
    for code in range(n_clusters):
        members = np.flatnonzero(labels == code)
        count = int(len(members))
        original_center = original[code].copy()
        if count < threshold:
            entries.append({"center": original_center, "weight": count,
                            "split_id": None, "source": code})
            continue
        subgraph = induced_subgraph(adjacency, node_positions[members])
        part = normalized_cut_partition(subgraph)
        if not part["feasible"]:
            unsplittable.append({"code": code, "size": count, **part})
            entries.append({"center": original_center, "weight": count,
                            "split_id": None, "source": code})
            continue
        left = members[np.asarray(part["side_a"], dtype=np.int64)]
        right = members[np.asarray(part["side_b"], dtype=np.int64)]
        center_a = np.mean(encoded[left], axis=0).astype(np.float32)
        center_b = np.mean(encoded[right], axis=0).astype(np.float32)
        split_record = {
            "code": code, "size": count, "edges": part["edges"],
            "side_a_size": part["side_a_size"], "side_b_size": part["side_b_size"],
            "internal_a": part["internal_a"], "internal_b": part["internal_b"],
            "cross_edges": part["cross_edges"], "ncut": part["ncut"],
            "isolated_nodes": part["isolated_nodes"],
            "zero_fiedler_nodes": part["zero_fiedler_nodes"],
            "partition_mode": part["partition_mode"],
            "n_components": part["n_components"],
            "fiedler_min": part["fiedler_min"], "fiedler_max": part["fiedler_max"],
        }
        if float(np.linalg.norm((center_a - center_b).astype(np.float64))) <= 1e-12:
            fallback.append({"code": code, "reason": "coincident_split_centers"})
            entries.append({"center": original_center, "weight": count,
                            "split_id": None, "source": code})
            continue
        split_details.append(split_record)
        entries.append({"center": center_a, "weight": int(len(left)),
                        "split_id": code, "source": code})
        entries.append({"center": center_b, "weight": int(len(right)),
                        "split_id": code, "source": code})

    merged: list[dict] = []
    if len(entries) > n_clusters:
        while len(entries) > n_clusters:
            best = None
            for i in range(len(entries)):
                for j in range(i + 1, len(entries)):
                    if entries[i]["split_id"] is not None and entries[i]["split_id"] == entries[j]["split_id"]:
                        continue
                    distance = float(np.linalg.norm(
                        (entries[i]["center"] - entries[j]["center"]).astype(np.float64)))
                    both_unsplit = (entries[i]["split_id"] is None
                                    and entries[j]["split_id"] is None)
                    key = (0 if both_unsplit else 1, distance, i, j)
                    if best is None or key < best[0]:
                        best = (key, i, j)
            if best is None:
                raise RuntimeError("cannot reduce split centers without undoing a split")
            (_, distance, i, j), _, _ = best
            left, right = entries[i], entries[j]
            weight = int(left["weight"] + right["weight"])
            center = ((left["center"].astype(np.float64) * left["weight"]
                       + right["center"].astype(np.float64) * right["weight"])
                      / max(1, weight)).astype(np.float32)
            merged.append({"left": int(i), "right": int(j), "distance": distance,
                           "weight": weight, "sources": [left["source"], right["source"]]})
            entries[i] = {"center": center, "weight": weight, "split_id": None,
                          "source": left["source"]}
            entries.pop(j)
    if len(entries) != n_clusters:
        raise RuntimeError(f"first-level center count is {len(entries)}, expected {n_clusters}")
    centers = np.stack([entry["center"] for entry in entries]).astype(np.float32)
    if not np.isfinite(centers).all():
        raise ValueError("first-level centers contain non-finite values")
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
                raise RuntimeError("could not make first-level centers distinct")
    pair_distances = [float(np.linalg.norm((centers[i] - centers[j]).astype(np.float64)))
                      for i in range(len(centers)) for j in range(i + 1, len(centers))]
    min_center_distance = min(pair_distances) if pair_distances else float("inf")
    duplicate_pairs = int(sum(distance <= 1e-9 for distance in pair_distances))
    mode = "normalized_cut" if split_details else "zero_structure"
    receipt = {
        "schema": "genrec.issue471.graphcut_init/1",
        "mode": mode,
        "seed": int(seed),
        "n_clusters": n_clusters,
        "threshold": threshold,
        "threshold_multiplier": int(threshold_multiplier),
        "rows": int(len(encoded)),
        "graph_sha256": GRAPH_SHA256,
        "item_ids_sha256": ITEMS_SHA256,
        "train_sha256": TRAIN_SHA256,
        "overloaded": [int(code) for code in range(n_clusters)
                       if int(np.sum(labels == code)) >= threshold],
        "splits": len(split_details),
        "split_details": split_details,
        "unsplittable": unsplittable,
        "fallback": fallback,
        "merged": merged,
        "perturbed_centers": sorted(set(perturbed)),
        "actual_centers": int(len(centers)),
        "min_center_distance": min_center_distance,
        "duplicate_pairs": duplicate_pairs,
        "centers_sha256": _centers_sha256(centers),
    }
    return centers, receipt
