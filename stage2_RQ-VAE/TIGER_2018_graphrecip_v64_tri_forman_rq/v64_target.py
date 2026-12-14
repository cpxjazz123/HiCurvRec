"""Issue #1187: reciprocal Forman-curvature gradient transport target (T64).

The target is deterministic from the frozen undirected 2018 graph and the
frozen Phase-1 reciprocal target T0:

    F_ij = 4 - d_i - d_j + 3 * T_ij
    g_i  = sum_{triangles (i,j,k)} (F_ij-F_ik) * (h_j-h_k)
           / max(1, triangles(i) * ||h||_scale)
    T64  = T0 + g

No gain, eta, lambda or fitted threshold exists.  The graph has no triangles or
all curvature differences vanish -> g is zero and T64 is bit-identical to T0.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

import graphcoord as GC

SEED = 42
RANK = 32
SECOND_ORDER = 0.0
TARGET_RULE_ID = "forman.triangle_gradient_transport.v1"
TARGET_SCHEMA = "genrec.issue1187.v64_target/1"
PHASE1_TARGET = GC.repo_root() / "results/research/issue956/graphrecip_k64_base_coords.npz"
PHASE1_TARGET_SHA = "e0bb9189e6db2dfa755770a63efec0e61ee915ad0f1a6cf2cc0b015994cf6f23"
TARGET_REL = ("results", "research", "issue1187", "v64_target.npz")
IDENTITY_REL = ("results", "research", "issue1187", "target_identity.json")


def _sha_file(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def binary_adjacency(adjacency) -> sparse.csr_matrix:
    a = sparse.csr_matrix(adjacency, dtype=np.float64).copy()
    if a.shape[0] != a.shape[1] or (a - a.T).nnz:
        raise ValueError("behaviour graph must be square and symmetric")
    a.data = np.ones_like(a.data, dtype=np.float64)
    a.setdiag(0.0)
    a.eliminate_zeros()
    return a.tocsr()


def triangle_counts(binary) -> sparse.csr_matrix:
    b = binary_adjacency(binary)
    common = (b @ b).tocsr()
    t = common.multiply(b).tocsr()
    t.setdiag(0.0)
    t.eliminate_zeros()
    return t


def forman_curvature(binary, triangles=None) -> sparse.csr_matrix:
    b = binary_adjacency(binary)
    t = triangle_counts(b) if triangles is None else sparse.csr_matrix(triangles)
    degree = np.asarray(b.sum(axis=1)).ravel()
    if t.shape != b.shape:
        raise ValueError("triangle matrix shape mismatch")
    f = b.copy().astype(np.float64)
    rows = np.repeat(np.arange(b.shape[0], dtype=np.int64), np.diff(f.indptr))
    cols = np.asarray(f.indices, dtype=np.int64)
    t_values = np.asarray(t.tocsr()[rows, cols]).ravel()
    f.data = 4.0 - degree[rows] - degree[cols] + 3.0 * t_values
    f.setdiag(0.0)
    # Keep zero-curvature edges: F_ij == 0 is a real edge and must remain
    # visible to curvature_gradient().
    return f


def curvature_gradient(binary, forman, h, valid=None):
    """Return (g, triangle_count, h_scale) exactly from the issue formula."""
    b = binary_adjacency(binary).tocsr()
    f = sparse.csr_matrix(forman, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    if b.shape[0] != h.shape[0] or h.ndim != 2:
        raise ValueError("graph/feature shape mismatch")
    if f.shape != b.shape:
        raise ValueError("Forman matrix shape mismatch")
    valid = np.ones(len(h), dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    if valid.shape != (len(h),):
        raise ValueError("valid shape mismatch")
    if not valid.any():
        raise ValueError("no valid target rows")
    h_scale = float(np.linalg.norm(h[valid], axis=1).mean())
    if not np.isfinite(h_scale) or h_scale <= 0.0:
        raise ValueError("target scale must be finite and positive")
    # Zero-curvature edges may be absent from the sparse F matrix.  Look up
    # curvature by the binary graph edge set and default to exactly 0.0.
    f_value = {}
    for r, c in zip(*b.nonzero()):
        f_value[(int(r), int(c))] = float(f[r, c])
    g = np.zeros_like(h, dtype=np.float64)
    tri_count = np.zeros(len(h), dtype=np.int64)
    for i in range(b.shape[0]):
        nbrs = b.indices[b.indptr[i]:b.indptr[i + 1]].tolist()
        for pos, j in enumerate(nbrs):
            fij = f_value.get((i, j), 0.0)
            for k in nbrs[pos + 1:]:
                if (j, k) not in f_value:
                    continue
                tri_count[i] += 1
                g[i] += (fij - f_value.get((i, k), 0.0)) * (h[j] - h[k])
    denom = np.maximum(1, tri_count * h_scale)
    g = g / denom[:, None]
    g[~valid] = 0.0
    if not np.isfinite(g).all():
        raise ValueError("non-finite gradient transport")
    return g, tri_count, h_scale


def _load_phase1():
    if _sha_file(PHASE1_TARGET) != PHASE1_TARGET_SHA:
        raise ValueError("Phase-1 target sha256 mismatch")
    with np.load(PHASE1_TARGET, allow_pickle=False) as z:
        t0 = np.asarray(z["coords"], dtype=np.float32)
        valid = np.asarray(z["valid"], dtype=bool)
        item_ids = np.asarray(z["item_ids"], dtype=np.int64)
    return t0, valid, item_ids


def build_target(adjacency=None, *, t0=None, valid=None, item_ids=None, curvature=None):
    if adjacency is None:
        adjacency = GC.load_adjacency()
    if t0 is None or valid is None or item_ids is None:
        t0, valid, item_ids = _load_phase1()
    t0 = np.asarray(t0, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    item_ids = np.asarray(item_ids, dtype=np.int64)
    if t0.ndim != 2 or t0.shape[1] != RANK:
        raise ValueError("T0 must be [items, 32]")
    if valid.shape != (len(t0),) or item_ids.shape != (len(t0),):
        raise ValueError("target mask/item mapping shape mismatch")
    b = binary_adjacency(adjacency)
    if b.shape[0] != len(t0):
        raise ValueError("graph/target item count mismatch")
    t = triangle_counts(b)
    f = forman_curvature(b, t) if curvature is None else sparse.csr_matrix(curvature, dtype=np.float64)
    if b.nnz == 0 or t.nnz == 0:
        g = np.zeros_like(t0)
        tri_count = np.zeros(len(t0), dtype=np.int64)
        h_scale = 1.0
        zero_flow = True
    else:
        g, tri_count, h_scale = curvature_gradient(b, f, t0, valid)
        zero_flow = not bool(np.any(g))
        if zero_flow:
            g = np.zeros_like(t0)
    t64 = t0 + g
    t64[~valid] = 0.0
    if zero_flow:
        # Preserve the exact Phase-1 bytes for the zero-flow branch.
        t64 = t0.astype(np.float32, copy=True)
    arrays = {
        "raw": t64.astype(np.float32),
        "coords": t64.astype(np.float32),
        "mu": np.zeros(RANK, dtype=np.float32),
        "sd": np.ones(RANK, dtype=np.float32),
        "valid": valid.astype(np.uint8),
        "item_ids": item_ids.astype(np.int64),
        "T0": t0.astype(np.float32),
        "g": g.astype(np.float32),
        "triangle_count": tri_count.astype(np.int64),
    }
    scalars = {
        "seed": SEED, "rank": RANK, "second_order": 0.0,
        "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
        "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256,
    }
    digest = GC._digest_arrays(arrays, scalars)
    arrays["content_digest"] = np.asarray(digest)
    identity = {
        "schema": TARGET_SCHEMA,
        "rule_id": TARGET_RULE_ID,
        "target_digest": digest,
        "t0_sha256": hashlib.sha256(np.ascontiguousarray(arrays["T0"]).tobytes()).hexdigest(),
        "g_sha256": hashlib.sha256(np.ascontiguousarray(arrays["g"]).tobytes()).hexdigest(),
        "forman_edges": int(f.nnz),
        "triangles": int(tri_count.sum() // 3),
        "tri_count_sum": int(tri_count.sum()),
        "h_scale": float(h_scale),
        "zero_flow": bool(zero_flow),
        "valid": int(valid.sum()),
        "items": int(len(t0)),
        "seed": SEED,
        "rank": RANK,
        "graph_sha256": GC.GRAPH_SHA256,
        "phase1_target_sha256": PHASE1_TARGET_SHA,
        "target_rule": "F_ij=4-d_i-d_j+3*T_ij; g_i=sum_tri(F_ij-F_ik)(h_j-h_k)/max(1,tri_i*||h||)",
    }
    return arrays, identity


def save_target(arrays, identity, *, target_path=None, identity_path=None):
    target_path = Path(target_path) if target_path is not None else GC.repo_root().joinpath(*TARGET_REL)
    identity_path = Path(identity_path) if identity_path is not None else GC.repo_root().joinpath(*IDENTITY_REL)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    identity_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {key: value for key, value in arrays.items()}
    payload.update({
        "seed": np.asarray(SEED, dtype=np.int64),
        "rank": np.asarray(RANK, dtype=np.int64),
        "second_order": np.asarray(0.0, dtype=np.float32),
        "graph_sha256": np.asarray(GC.GRAPH_SHA256),
        "train_sha256": np.asarray(GC.TRAIN_SHA256),
        "items_sha256": np.asarray(GC.ITEMS_SHA256),
        "metadata_sha256": np.asarray(GC.METADATA_SHA256),
    })
    np.savez_compressed(target_path, **payload)
    identity = dict(identity)
    identity["target_path"] = str(target_path.resolve().relative_to(GC.repo_root().resolve()))
    identity["target_sha256"] = _sha_file(target_path)
    identity_path.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    return target_path, identity_path


def load_identity(path=None):
    path = Path(path) if path is not None else GC.repo_root().joinpath(*IDENTITY_REL)
    identity = json.loads(Path(path).read_text(encoding="utf-8"))
    target = Path(identity["target_path"])
    if not target.is_absolute():
        target = GC.repo_root() / target
    if _sha_file(target) != identity["target_sha256"]:
        raise ValueError("v64 target sha256 mismatch")
    return identity


if __name__ == "__main__":
    arrays, identity = build_target()
    target, idpath = save_target(arrays, identity)
    print(json.dumps({"target": str(target), "identity": str(idpath), **identity}, indent=2))
