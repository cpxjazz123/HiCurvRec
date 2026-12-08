"""Issue #673: 2-simplex (triangle-face) diffusion expert for graphm3.

The frozen edge channel is ``G = S + 0.5 S^2`` from graphm3.  This module adds a
face channel built from all 3-cliques of the triangle-motif graph and mixes the
two channels with a lambda computed once from the training graph's local
clustering coefficient.  No hyperparameter is selected by test recall.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

import graphcoord as GC
import graphm3 as GM3

RANK = 32
SEED = 42
SECOND_ORDER = 0.5
FACE_EDGES = 3
KAPPA = max(1.0 - FACE_EDGES / 6.0, 1e-6)
TARGET_REL = ("results", "research", "issue673", "graphm3_simplicialcurv_coords.npz")
IDENTITY_REL = ("results", "research", "issue673", "graphm3_simplicialcurv_identity.json")
TARGET_SHA256 = "f18763013509fc2773692199b175ebc7b7a8ba71954ad24ef26785f6fceaf171"
TARGET_SCHEMA = "genrec.issue673.graphm3_simplicialcurv_coords/1"
TARGET_RULE_ID = "simplicial_face_diffusion.m3.v1"


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if ((candidate / "stage2_RQ-VAE" / "baseline").is_dir()
                and (candidate / "results").is_dir()
                and (candidate / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy").is_file()):
            return candidate
    raise FileNotFoundError("repository root not found above " + str(here))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _binary(a) -> sparse.csr_matrix:
    b = sparse.csr_matrix(a).astype(np.float64).copy()
    b.sum_duplicates()
    b.data = np.ones_like(b.data)
    b.setdiag(0.0)
    b.eliminate_zeros()
    return b


def enumerate_faces(triangle_adjacency) -> np.ndarray:
    """Return each 3-clique of the motif graph once as ``(i < j < k)``."""
    b = _binary(triangle_adjacency)
    n = b.shape[0]
    faces: list[tuple[int, int, int]] = []
    indptr, indices = b.indptr, b.indices
    for i in range(n):
        ni = indices[indptr[i]:indptr[i + 1]]
        ni = ni[ni > i]
        if len(ni) < 2:
            continue
        nset = set(int(v) for v in ni)
        for j in ni:
            nj = indices[indptr[int(j)]:indptr[int(j) + 1]]
            for k in nj:
                k = int(k)
                if k > int(j) and k in nset:
                    faces.append((i, int(j), k))
    if not faces:
        return np.zeros((0, 3), dtype=np.int64)
    out = np.asarray(faces, dtype=np.int64)
    out = np.unique(out, axis=0)
    return out


def edge_weights(triangle_adjacency) -> dict:
    """Undirected edge triangle counts and normalized weights."""
    a = sparse.csr_matrix(triangle_adjacency, dtype=np.float64).tocoo()
    upper = a.row < a.col
    values = np.asarray(a.data[upper], dtype=np.float64)
    if not len(values):
        return {"counts": values, "weights": values, "max_count": 0.0}
    maximum = float(values.max())
    return {"counts": values, "weights": values / maximum, "max_count": maximum}


def local_clustering(triangle_adjacency) -> tuple[float, int]:
    """Mean local clustering of the motif graph over nodes with degree > 1."""
    b = _binary(triangle_adjacency)
    degree = np.asarray(b.sum(axis=1)).ravel()
    mask = degree > 1
    if not mask.any():
        return 0.0, 0
    per_node = np.asarray((b @ b).multiply(b).sum(axis=1)).ravel() / 2.0
    local = 2.0 * per_node[mask] / (degree[mask] * (degree[mask] - 1.0))
    return float(np.clip(local.mean(), 0.0, 1.0)), int(mask.sum())


def face_incidence(adjacency, faces: np.ndarray) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Weighted node-face incidence and the per-face combinatorial curvature."""
    n = int(adjacency.shape[0])
    a = sparse.csr_matrix(adjacency, dtype=np.float64)
    f = len(faces)
    if f == 0:
        return sparse.csr_matrix((n, 0), dtype=np.float64), np.zeros(0, dtype=np.float64)
    ew = edge_weights(adjacency)["weights"]
    # A is symmetric; build a dictionary of the unique upper-triangle edges.
    coo = a.tocoo()
    upper = coo.row < coo.col
    edge_map = {(int(u), int(v)): float(w) for u, v, w in
                zip(coo.row[upper], coo.col[upper], coo.data[upper])}
    rows, cols, data = [], [], []
    for fi, (i, j, k) in enumerate(faces):
        i, j, k = int(i), int(j), int(k)
        w_ij = edge_map.get((i, j), 0.0)
        w_ik = edge_map.get((i, k), 0.0)
        w_jk = edge_map.get((j, k), 0.0)
        for node, weights in ((i, (w_ij, w_ik)), (j, (w_ij, w_jk)), (k, (w_ik, w_jk))):
            rows.append(node)
            cols.append(fi)
            data.append(0.5 * (weights[0] + weights[1]))
    h = sparse.csr_matrix((data, (rows, cols)), shape=(n, f), dtype=np.float64)
    return h, np.full(f, KAPPA, dtype=np.float64)


def face_diffusion(adjacency, faces: np.ndarray) -> tuple[sparse.csr_matrix, dict]:
    """``P_T = D_v^-1 H W_T D_e^-1 H^T`` with zero rows for empty faces."""
    n = int(adjacency.shape[0])
    if len(faces) == 0:
        return sparse.csr_matrix((n, n), dtype=np.float64), {
            "faces": 0, "face_edges": 0, "face_weight_mean": 0.0}
    h, kappa = face_incidence(adjacency, faces)
    w = sparse.diags(kappa, format="csr")
    hw = (h @ w).tocsr()
    d_v = np.asarray(hw.sum(axis=1)).ravel()
    inv_v = np.zeros_like(d_v)
    inv_v[d_v > 0] = 1.0 / d_v[d_v > 0]
    d_e = np.asarray(h.sum(axis=0)).ravel()
    inv_e = np.zeros_like(d_e)
    inv_e[d_e > 0] = 1.0 / d_e[d_e > 0]
    p = (sparse.diags(inv_v, format="csr") @ hw
         @ sparse.diags(inv_e, format="csr") @ h.T).tocsr()
    p.setdiag(0.0)
    p.eliminate_zeros()
    p = ((p + p.T) * 0.5).tocsr()
    p.eliminate_zeros()
    if (p - p.T).nnz != 0 or np.any(p.data < 0):
        raise ValueError("invalid face diffusion")
    return p, {
        "faces": int(len(faces)),
        "face_edges": int(p.nnz // 2),
        "face_weight_mean": float(kappa.mean()),
        "node_degree_mean": float(d_v[d_v > 0].mean()) if np.any(d_v > 0) else 0.0,
    }


def build_target(graph, item_ids, *, seed: int = SEED, rank: int = RANK,
                 lambda_override: float | None = None) -> tuple[dict, dict]:
    item_ids = np.asarray(item_ids, dtype=np.int64)
    n = int(graph.shape[0])
    if item_ids.shape != (n,) or not np.array_equal(np.sort(item_ids), np.arange(n, dtype=np.int64)):
        raise ValueError("item ids must be the frozen contiguous 0..N-1 mapping")
    # The frozen edge channel and the frozen baseline target.
    _, edge_g, degree = GM3.motif_matrix(graph)
    motif = GM3.triangle_adjacency(graph)
    faces = enumerate_faces(motif)
    if lambda_override is None:
        lam, clustering_nodes = local_clustering(motif)
        lambda_source = "mean_local_clustering"
    else:
        lam = float(np.clip(lambda_override, 0.0, 1.0))
        clustering_nodes = 0
        lambda_source = "override"
    if lambda_override is not None and not (0.0 <= lambda_override <= 1.0):
        raise ValueError("lambda_override must lie in [0, 1]")
    identity_base = {
        "schema": TARGET_SCHEMA,
        "rule_id": TARGET_RULE_ID,
        "lambda": float(lam),
        "lambda_source": lambda_source,
        "clustering_nodes": int(clustering_nodes),
        "faces": int(len(faces)),
        "face_weight_mean": float(KAPPA),
        "face_edges": 0,
        "motif_edges": int(motif.nnz // 2),
        "triangles": int(round(float(motif.sum()) / 6.0)),
    }
    # Zero-face and zero-lambda are the frozen edge target by definition.
    if len(faces) == 0 or lam == 0.0:
        arrays = GM3.build_arrays(graph, item_ids, seed=seed, rank=rank)
        identity = {
            **identity_base,
            "target_digest": str(arrays["content_digest"]),
            "edge_spectral_norm": float(np.linalg.norm(arrays["raw"])),
            "spectral_diff": 0.0,
            "relative_spectral_diff": 0.0,
            "graph_sha256": GC.GRAPH_SHA256,
            "train_sha256": GC.TRAIN_SHA256,
            "items_sha256": GC.ITEMS_SHA256,
            "metadata_sha256": GC.METADATA_SHA256,
            "seed": int(seed), "rank": int(rank), "second_order": float(SECOND_ORDER),
            "zero_curve_exact": True,
        }
        return arrays, identity
    p_face, face_stats = face_diffusion(motif, faces)
    p = ((1.0 - lam) * edge_g + lam * p_face).tocsr()
    p.setdiag(0.0)
    p.eliminate_zeros()
    p = ((p + p.T) * 0.5).tocsr()
    p.eliminate_zeros()
    valid = degree > 0
    raw = GC.truncated_svd(p, rank=rank, seed=seed).astype(np.float64)
    coords, mu, sd = GC.standardize(raw, valid)
    arrays = {
        "raw": raw.astype(np.float32), "coords": coords.astype(np.float32),
        "mu": mu.astype(np.float32), "sd": sd.astype(np.float32),
        "valid": valid.astype(np.uint8), "item_ids": item_ids.astype(np.int64),
    }
    scalars = {"seed": int(seed), "rank": int(rank), "second_order": float(SECOND_ORDER),
               "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
               "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256}
    arrays["content_digest"] = np.asarray(GC._digest_arrays(arrays, scalars))
    arrays.update(scalars)
    # Spectral difference against the frozen edge target (audit only).
    base = GM3.build_arrays(graph, item_ids, seed=seed, rank=rank)
    diff = raw - np.asarray(base["raw"], dtype=np.float64)
    base_norm = float(np.linalg.norm(base["raw"]))
    identity = {
        **identity_base,
        **face_stats,
        "target_digest": str(arrays["content_digest"]),
        "edge_spectral_norm": base_norm,
        "spectral_diff": float(np.linalg.norm(diff)),
        "relative_spectral_diff": float(np.linalg.norm(diff) / base_norm) if base_norm else 0.0,
        "graph_sha256": GC.GRAPH_SHA256,
        "train_sha256": GC.TRAIN_SHA256,
        "items_sha256": GC.ITEMS_SHA256,
        "metadata_sha256": GC.METADATA_SHA256,
        "seed": int(seed), "rank": int(rank), "second_order": float(SECOND_ORDER),
        "zero_curve_exact": False,
    }
    return arrays, identity


def save_target(arrays: dict, identity: dict, target_path=None, identity_path=None) -> tuple[Path, Path]:
    target_path = Path(target_path) if target_path is not None else repo_root().joinpath(*TARGET_REL)
    identity_path = Path(identity_path) if identity_path is not None else repo_root().joinpath(*IDENTITY_REL)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    identity_path.parent.mkdir(parents=True, exist_ok=True)
    GC.save_arrays(target_path, arrays)
    identity = dict(identity)
    identity["target_path"] = str(target_path)
    identity["target_sha256"] = _sha256(target_path)
    identity["target_digest"] = str(arrays["content_digest"])
    identity_path.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    return target_path, identity_path


def load_identity(path=None) -> dict:
    path = Path(path) if path is not None else repo_root().joinpath(*IDENTITY_REL)
    identity = json.loads(path.read_text(encoding="utf-8"))
    if _sha256(Path(identity["target_path"])) != identity["target_sha256"]:
        raise ValueError("simplicial m3 target sha256 disagrees with identity")
    return identity
