"""Issue #480: connected-backbone and anchor initialization of the L1 codebook.

The baseline KMeans L1 rows are kept as the starting point.  For each cluster we
induce the frozen training graph, keep its connected skeleton, choose high-degree
anchors, assign every member to the nearest anchor by graph hops, and replace the
single KMeans center with the anchors plus weighted local KMeans centers.
"""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import KMeans

SEED = 42
CENTERS = 256
SKELETON_FRACTION = 0.5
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
    """Load the hash-bound undirected 2018 graph and identity item map."""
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
    adjacency = adjacency.tocsr()
    nodes = np.asarray(nodes, dtype=np.int64)
    if nodes.ndim != 1 or len(nodes) == 0:
        raise ValueError("induced subgraph needs a non-empty node vector")
    if np.any(nodes < 0) or np.any(nodes >= adjacency.shape[0]):
        raise ValueError("induced subgraph node outside the graph")
    if len(np.unique(nodes)) != len(nodes):
        raise ValueError("induced subgraph nodes contain duplicates")
    return adjacency[np.ix_(nodes, nodes)].tocsr()


def _largest_component(subgraph: sparse.csr_matrix):
    n_components, labels = connected_components(subgraph, directed=False)
    if n_components == 0:
        return np.empty(0, dtype=np.int64)
    counts = np.bincount(labels, minlength=n_components)
    return np.flatnonzero(labels == int(np.argmax(counts))).astype(np.int64)


def _bridge_components(subgraph: sparse.csr_matrix, core: np.ndarray) -> list[np.ndarray]:
    """Split a connected core at bridges, but keep a tree/star as one skeleton.

    Removing all bridges from two dense cliques joined by one edge yields the two
    cliques.  Removing all bridges from a star yields singleton leaves; that is
    not a useful skeleton, so a split is accepted only when every retained piece
    has at least half the core size.
    """
    graph = nx.Graph()
    graph.add_nodes_from(int(node) for node in core)
    coo = subgraph.tocoo()
    for left, right in zip(coo.row.tolist(), coo.col.tolist()):
        if left < right and left in graph and right in graph:
            graph.add_edge(int(left), int(right))
    bridge_edges = list(nx.bridges(graph))
    if not bridge_edges:
        return [core]
    graph.remove_edges_from(bridge_edges)
    pieces = [np.asarray(sorted(component), dtype=np.int64)
              for component in nx.connected_components(graph)]
    pieces.sort(key=lambda nodes: (-len(nodes), int(nodes[0])))
    threshold = max(1, len(core) // 2)
    retained = [piece for piece in pieces if len(piece) >= threshold]
    return retained if retained else [core]


def skeleton_components(adjacency: sparse.csr_matrix, member_nodes: np.ndarray) -> dict:
    """Return the graph skeleton components and their anchor nodes.

    The largest connected component must cover at least half of the L1 cluster;
    otherwise the code is ``no_backbone`` and is left at its baseline center.
    """
    member_nodes = np.asarray(member_nodes, dtype=np.int64)
    if len(member_nodes) == 0:
        return {"feasible": False, "reason": "empty", "components": [], "anchors": []}
    subgraph = induced_subgraph(adjacency, member_nodes)
    if subgraph.nnz == 0:
        return {"feasible": False, "reason": "no_backbone", "components": [], "anchors": []}
    core = _largest_component(subgraph)
    if len(core) == 0:
        return {"feasible": False, "reason": "no_backbone", "components": [], "anchors": []}
    if len(core) < int(math.ceil(SKELETON_FRACTION * len(member_nodes))):
        return {"feasible": False, "reason": "no_backbone", "components": [], "anchors": []}
    components = _bridge_components(subgraph, core)
    anchors: list[int] = []
    for component in components:
        # Core number is the requested density signal; degree breaks ties.  A
        # complete graph K4 has core=3 for all nodes and two anchors.
        local = subgraph[np.ix_(component, component)].tocsr()
        graph = nx.from_scipy_sparse_array(local)
        cores = nx.core_number(graph)
        degree = dict(graph.degree())
        # ``component`` holds local member indices, while ``local`` renumbers
        # them to 0..len(component)-1.  Map the ranking back to the member table.
        ordered_slots = sorted(range(len(component)),
                               key=lambda slot: (-int(cores[slot]), -int(degree[slot]), int(component[slot])))
        take = int(math.ceil(math.sqrt(len(component))))
        anchors.extend(int(component[slot]) for slot in ordered_slots[:take])
    return {
        "feasible": True,
        "reason": "ok",
        "core": core,
        "components": components,
        "anchors": anchors,
        "skeleton_size": int(sum(len(component) for component in components)),
        "n_components": int(len(components)),
    }


def _anchor_distances(subgraph: sparse.csr_matrix, anchors: list[int]) -> dict[int, int]:
    """Shortest hop count from any anchor inside one induced L1 subgraph."""
    graph = nx.from_scipy_sparse_array(subgraph)
    distance: dict[int, int] = {}
    for anchor in anchors:
        for node, hops in nx.single_source_shortest_path_length(graph, int(anchor)).items():
            old = distance.get(int(node))
            if old is None or hops < old:
                distance[int(node)] = int(hops)
    return distance


def _allocate_extras(total: int, weights: list[float], capacities: list[int]) -> list[int]:
    """Deterministic largest-remainder allocation with bounds."""
    n = len(weights)
    if n == 0:
        return []
    if total <= 0:
        return [0] * n
    base = [0] * n
    remaining = int(total)
    # Every group with capacity gets one before proportional allocation.
    for index in range(n):
        if remaining and capacities[index] > 0:
            base[index] += 1
            remaining -= 1
    while remaining > 0:
        positive = [index for index in range(n)
                    if capacities[index] > base[index] and weights[index] > 0]
        if not positive:
            positive = [index for index in range(n)
                        if capacities[index] > base[index]]
        if not positive:
            break
        weight_sum = sum(max(0.0, weights[index]) for index in positive) or float(len(positive))
        quotas = {index: max(0.0, weights[index]) / weight_sum * remaining for index in positive}
        added = 0
        for index in sorted(positive, key=lambda i: (-quotas[i], i)):
            room = capacities[index] - base[index]
            if room <= 0:
                continue
            amount = min(room, int(math.floor(quotas[index])))
            if amount <= 0 and remaining - added > 0:
                amount = 1
            if amount:
                base[index] += amount
                remaining -= amount
                added += amount
            if remaining <= 0:
                break
        if added == 0:
            break
    return base


def _cross_density(codes: list[int], members_by_code, adjacency, node_positions) -> dict:
    node_code = {node: code for code in codes for node in node_positions[members_by_code[code]]}
    coo = adjacency.tocoo()
    counts: dict[tuple[int, int], int] = defaultdict(int)
    for left, right in zip(coo.row.tolist(), coo.col.tolist()):
        if left >= right:
            continue
        a, b = node_code.get(left), node_code.get(right)
        if a is None or b is None or a == b:
            continue
        counts[(min(a, b), max(a, b))] += 1
    scores = {}
    for index, left in enumerate(sorted(codes)):
        for right in sorted(codes)[index + 1:]:
            denom = max(1, len(members_by_code[left]) * len(members_by_code[right]))
            scores[(left, right)] = counts.get((left, right), 0) / denom
    return scores


def build_l1_centers(encoded: np.ndarray, labels: np.ndarray,
                     train_item_ids: np.ndarray, adjacency: sparse.csr_matrix,
                     graph_item_ids: np.ndarray, *, n_clusters: int = CENTERS,
                     seed: int = SEED, baseline_centers: np.ndarray | None = None):
    """Return exactly ``n_clusters`` L1 centers plus a deterministic receipt."""
    encoded = np.asarray(encoded, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    train_item_ids = np.asarray(train_item_ids, dtype=np.int64)
    graph_item_ids = np.asarray(graph_item_ids, dtype=np.int64)
    if encoded.ndim != 2 or len(encoded) != len(train_item_ids) or len(labels) != len(encoded):
        raise ValueError("encoded rows, ids and labels disagree")
    if not np.isfinite(encoded).all():
        raise ValueError("encoded features contain non-finite values")
    n_clusters = int(n_clusters)
    if n_clusters <= 0 or len(encoded) < n_clusters:
        raise ValueError("n_clusters must be positive and no larger than the rows")
    item_to_node = {int(item): index for index, item in enumerate(graph_item_ids)}
    missing = [int(item) for item in train_item_ids if int(item) not in item_to_node]
    if missing:
        raise ValueError("training item ids missing from graph: " + repr(missing[:5]))
    node_positions = np.asarray([item_to_node[int(item)] for item in train_item_ids], dtype=np.int64)

    if baseline_centers is None:
        kmeans = KMeans(n_clusters=n_clusters, n_init="auto", random_state=int(seed)).fit(encoded)
        fit_labels = np.asarray(kmeans.labels_, dtype=np.int64)
        baseline_centers = np.asarray(kmeans.cluster_centers_, dtype=np.float32)
    else:
        baseline_centers = np.asarray(baseline_centers, dtype=np.float32)
        fit_labels = np.asarray(labels, dtype=np.int64)
        if baseline_centers.shape != (n_clusters, encoded.shape[1]):
            raise ValueError("baseline centers have the wrong shape")
    if labels.shape != fit_labels.shape:
        raise ValueError("labels shape disagrees")
    # The caller supplies the exact baseline partition/centers; do not refit.

    members_by_code = {code: np.flatnonzero(fit_labels == code) for code in range(n_clusters)}
    entries: list[dict] = []
    receipts: list[dict] = []
    for code in range(n_clusters):
        members = members_by_code[code]
        if len(members) == 0:
            entries.append({"centers": baseline_centers[code][None, :], "weight": 0,
                            "source": code, "split": False, "anchors": []})
            receipts.append({"code": code, "size": 0, "feasible": False,
                             "reason": "empty", "components": 0, "anchors": 0,
                             "skeleton_size": 0, "unreachable": 0})
            continue
        member_nodes = node_positions[members]
        skeleton = skeleton_components(adjacency, member_nodes)
        if not skeleton["feasible"]:
            entries.append({"centers": baseline_centers[code][None, :], "weight": len(members),
                            "source": code, "split": False, "anchors": []})
            receipts.append({"code": code, "size": int(len(members)), "feasible": False,
                             "reason": skeleton["reason"], "components": 0, "anchors": 0,
                             "skeleton_size": 0, "unreachable": 0})
            continue
        subgraph = induced_subgraph(adjacency, member_nodes)
        anchors = [int(node) for node in skeleton["anchors"]]
        distances = _anchor_distances(subgraph, anchors)
        assigned = []
        weights = []
        unreachable = 0
        for local_index in range(len(members)):
            anchor = min(anchors, key=lambda item: (distances.get(item, 10 ** 9), item))
            hops = distances.get(local_index)
            weight = 0.0 if hops is None or hops <= 0 else 1.0 / math.sqrt(float(hops))
            if hops is None:
                unreachable += 1
                # Keep the member in the allocation; fall back to encoder distance
                # only to decide which anchor owns it.
                anchor = min(anchors,
                             key=lambda item: (float(np.linalg.norm(
                                 encoded[members[local_index]] - encoded[members[item]])), item))
            assigned.append((local_index, anchor))
            weights.append((local_index, weight))
        group_members: dict[int, list[int]] = {anchor: [] for anchor in anchors}
        group_weights: dict[int, list[float]] = {anchor: [] for anchor in anchors}
        for local_index, anchor in assigned:
            if local_index in anchors:
                continue
            group_members[anchor].append(local_index)
            group_weights[anchor].append(dict(weights)[local_index])
        anchor_centers = [encoded[members[anchor]] for anchor in anchors]
        candidates = [np.asarray(center, dtype=np.float32) for center in anchor_centers]
        # Local KMeans extra clusters are allocated after the global total is known.
        entries.append({"centers": np.stack(candidates).astype(np.float32),
                        "weight": len(members), "source": code, "split": True,
                        "anchors": anchors, "members": members,
                        "group_members": group_members,
                        "group_weights": group_weights,
                        "baseline_center": baseline_centers[code]})
        receipts.append({"code": code, "size": int(len(members)), "feasible": True,
                         "reason": "ok", "components": int(skeleton["n_components"]),
                         "anchors": int(len(anchors)), "skeleton_size": int(skeleton["skeleton_size"]),
                         "unreachable": int(unreachable)})

    base_total = sum(len(entry["centers"]) for entry in entries)
    extras = max(0, n_clusters - base_total)
    if extras:
        groups = [entry for entry in entries if entry["split"]]
        if groups:
            weights = [float(sum(entry["group_weights"][anchor])) for entry in groups
                       for anchor in entry["anchors"]]
            capacities = [max(0, len(entry["group_members"][anchor])) for entry in groups
                          for anchor in entry["anchors"]]
            allocations = _allocate_extras(extras, weights, capacities)
            cursor = 0
            for entry in groups:
                for anchor in entry["anchors"]:
                    extra = allocations[cursor]
                    cursor += 1
                    if extra <= 0:
                        continue
                    local = np.asarray(entry["group_members"][anchor], dtype=np.int64)
                    if len(local) == 0:
                        continue
                    local_weight = np.asarray(entry["group_weights"][anchor], dtype=np.float64)
                    local_weight = np.maximum(local_weight, 1e-8)
                    kmeans_local = KMeans(n_clusters=min(int(extra), len(local)),
                                          n_init="auto", random_state=int(seed)).fit(
                        encoded[entry["members"][local]], sample_weight=local_weight)
                    entry["centers"] = np.concatenate(
                        [entry["centers"], np.asarray(kmeans_local.cluster_centers_, dtype=np.float32)],
                        axis=0)

    # If splitting raised the total above 256, merge unprocessed source codes by
    # graph cross-edge density.  If that is insufficient, trim the lowest-weight
    # local centers; the anchor itself is never discarded.
    while sum(len(entry["centers"]) for entry in entries) > n_clusters:
        unprocessed = [entry for entry in entries if not entry["split"]]
        if len(unprocessed) >= 2:
            by_code = {entry["source"]: entry for entry in entries}
            all_codes = sorted(by_code)
            scores = _cross_density(all_codes, members_by_code, adjacency, node_positions)
            chosen = None
            for (left, right), score in sorted(scores.items(),
                                               key=lambda item: (-item[1], item[0])):
                if left in by_code and right in by_code and not by_code[left]["split"] \
                        and not by_code[right]["split"]:
                    chosen = (left, right, score)
                    break
            if chosen is None:
                break
            left, right, _ = chosen
            left_entry, right_entry = by_code[left], by_code[right]
            weight = left_entry["weight"] + right_entry["weight"]
            center = ((left_entry["centers"][0] * left_entry["weight"]
                       + right_entry["centers"][0] * right_entry["weight"])
                      / max(1, weight)).astype(np.float32)
            left_entry["centers"] = center[None, :]
            left_entry["weight"] = weight
            entries.pop(next(index for index, item in enumerate(entries) if item is right_entry))
            continue
        # Trim a processed local center: choose the smallest-weight group center.
        candidates = []
        for entry in entries:
            if not entry["split"] or len(entry["centers"]) <= 1:
                continue
            for anchor in entry["anchors"]:
                local = entry["group_members"][anchor]
                weight = float(sum(entry["group_weights"][anchor]))
                candidates.append((weight, entry["source"], anchor))
        if not candidates:
            break
        _, source, _ = min(candidates)
        target = next(entry for entry in entries if entry["source"] == source)
        target["centers"] = target["centers"][:-1]

    centers = np.concatenate([entry["centers"] for entry in entries], axis=0).astype(np.float32)
    # The total must be exact.  A growth path should be impossible with the
    # baseline 256 codes, but fail closed instead of silently exporting fewer.
    if len(centers) < n_clusters:
        # Add capacity via extra local KMeans centers in the largest processed
        # groups, preserving the anchor centers.
        for entry in sorted((item for item in entries if item["split"]),
                            key=lambda item: -item["weight"]):
            if len(centers) >= n_clusters:
                break
            for anchor in entry["anchors"]:
                if len(centers) >= n_clusters:
                    break
                local = np.asarray(entry["group_members"][anchor], dtype=np.int64)
                if len(local) == 0:
                    continue
                extra = KMeans(n_clusters=1, n_init="auto", random_state=int(seed)).fit(
                    encoded[entry["members"][local]]).cluster_centers_.astype(np.float32)
                centers = np.concatenate([centers, extra], axis=0)
        if len(centers) != n_clusters:
            raise RuntimeError("could not conserve the L1 centre count: " + str(len(centers)))
    if len(centers) > n_clusters:
        raise RuntimeError("L1 centre count exceeds the budget")
    if not np.isfinite(centers).all():
        raise ValueError("L1 centers contain non-finite values")
    # Local KMeans can return a center exactly equal to an anchor/output row.
    # Make the table unique without changing the initialization structure.
    for left in range(len(centers)):
        for right in range(left + 1, len(centers)):
            if float(np.linalg.norm(centers[left] - centers[right])) <= 1e-9:
                scale = max(1.0, float(np.abs(centers[right]).max())) * 1e-5
                centers[right, right % centers.shape[1]] += scale
    duplicate_pairs = 0
    for left in range(len(centers)):
        for right in range(left + 1, len(centers)):
            if float(np.linalg.norm(centers[left] - centers[right])) <= 1e-9:
                duplicate_pairs += 1
    receipt = {
        "schema": "genrec.issue480.graphbone_init/1",
        "fix_issue": 480,
        "seed": int(seed), "n_clusters": int(n_clusters),
        "rows": int(len(encoded)), "actual_centers": int(len(centers)),
        "duplicate_pairs": int(duplicate_pairs),
        "centers_sha256": _centers_sha256(centers),
        "graph_sha256": GRAPH_SHA256, "item_ids_sha256": ITEMS_SHA256,
        "train_sha256": TRAIN_SHA256,
        "backbone_codes": int(sum(entry["split"] for entry in entries)),
        "no_backbone_codes": int(sum(not entry["split"] for entry in entries)),
        "skeleton_sizes": [item["skeleton_size"] for item in receipts],
        "anchor_counts": [item["anchors"] for item in receipts],
        "unreachable": [item["unreachable"] for item in receipts],
        "receipts": receipts,
        "baseline_center_sha256": _centers_sha256(baseline_centers),
    }
    return centers, receipt


def _centers_sha256(centers: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(centers, dtype=np.float32))
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode())
    digest.update(str(array.dtype).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()
