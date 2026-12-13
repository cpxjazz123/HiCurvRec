"""Issue #1148: frozen-L1 residual shape mode (owner-corrected contract).

F(e)      = 4 - d_i - d_j + 3 T(e)
F_orth(e) = F(e) - mean{F(e') : (min d_i,d_j, max d_i,d_j) identical}
w_e       = exp(clip(F_orth(e) / mean|F_orth|, -3, 3))   # signed, positive
L_C       = D_C - A_C . w_C                              # symmetric, row sums zero
u_C       = eigenvector at the largest non-uniform eigenvalue of L_C
spread_C  = std(F_orth on C edges)
beta_C    = spread_C / (1 + spread_C)
Delta_i   = beta_C * (I - P0_C)[u_C(i) * r_i]            # per-item, rank-32
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr

import graphrecip as GR

GRAPH_REL = ("assets", "behavior_graph_2018", "forward.npz")
GRAPH_SHA256 = "775f99b72897e3b3045d81b31fc0432f5e936da2aec3b1eb67524ba6267ba0fc"
EPS = 1e-12
RANK = 32


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def edge_curvatures(graph_path: Path) -> dict:
    if _sha256(graph_path) != GRAPH_SHA256:
        raise ValueError("frozen graph sha256 mismatch")
    forward = GR.load_forward(graph_path)
    a = GR.reciprocal_adjacency(forward).astype(np.float64)
    a.sum_duplicates(); a.data = np.ones_like(a.data); a.setdiag(0.0); a.eliminate_zeros()
    a = a.tocsr()
    n = int(a.shape[0])
    degree = np.asarray(a.sum(axis=1)).ravel().astype(np.float64)
    upper = sparse.triu(a, k=1).tocoo()
    rows = np.asarray(upper.row, dtype=np.int64)
    cols = np.asarray(upper.col, dtype=np.int64)
    if len(rows):
        triangles = np.asarray(a[rows].multiply(a[cols]).sum(axis=1)).ravel().astype(np.float64)
        f = 4.0 - degree[rows] - degree[cols] + 3.0 * triangles
        strata = np.stack([np.minimum(degree[rows], degree[cols]),
                           np.maximum(degree[rows], degree[cols])], axis=1).astype(np.int64)
        unique, ids = np.unique(strata, axis=0, return_inverse=True)
        counts = np.bincount(ids, minlength=len(unique)).astype(np.float64)
        means = np.bincount(ids, weights=f, minlength=len(unique)) / counts
        orth = f - means[ids]
    else:
        triangles = np.zeros(0, dtype=np.float64)
        f = np.zeros(0, dtype=np.float64)
        strata = np.zeros((0, 2), dtype=np.int64)
        unique = np.zeros((0, 2), dtype=np.int64)
        ids = np.zeros(0, dtype=np.int64)
        counts = np.zeros(0, dtype=np.int64)
        means = np.zeros(0, dtype=np.float64)
        orth = np.zeros(0, dtype=np.float64)
    scale = float(np.mean(np.abs(orth))) if len(orth) else 0.0
    if scale <= EPS:
        weights = np.ones_like(orth)
    else:
        weights = np.exp(np.clip(orth / scale, -3.0, 3.0))
    return {
        "adjacency": a, "edges": np.stack([rows, cols], axis=1).astype(np.int64),
        "degree": degree, "triangles": triangles, "curvature": f,
        "orth": orth, "weights": weights, "scale": scale,
        "strata": strata, "stratum_ids": ids, "stratum_counts": counts,
        "n_edges": int(len(rows)), "n_valid_nodes": int((degree > 0).sum()),
    }


def _sign_fix(u: np.ndarray) -> np.ndarray:
    """Largest-magnitude entry positive; ties by lowest index."""
    if u.size == 0:
        return u
    idx = int(np.argmax(np.abs(u)))
    if u[idx] < 0:
        u = -u
    return u


def _component_shape(cal: dict) -> dict:
    a = cal["adjacency"]
    degree = cal["degree"]
    valid = degree > 0
    n = int(a.shape[0])
    u = np.zeros(n, dtype=np.float64)
    beta_item = np.zeros(n, dtype=np.float64)
    if not np.any(valid):
        return {
            "u": u, "beta_item": beta_item, "valid": valid, "components": 0,
            "component_labels": np.full(n, -1, dtype=np.int64),
            "betas": np.zeros(0), "spreads": np.zeros(0),
            "laplacian_row_sum_max": 0.0, "rho_w_degree": 0.0,
            "scale": float(cal["scale"]), "edge_count": int(cal["n_edges"]),
        }
    sub = a[valid][:, valid].tocsr()
    ncomp, labels_valid = connected_components(sub, directed=False)
    labels = np.full(n, -1, dtype=np.int64)
    labels[np.flatnonzero(valid)] = labels_valid
    w_lookup = {}
    orth_lookup = {}
    for (i, j), value, weight in zip(cal["edges"], cal["orth"], cal["weights"]):
        key = (int(i), int(j))
        w_lookup[key] = float(weight)
        orth_lookup[key] = float(value)
    betas = np.zeros(ncomp, dtype=np.float64)
    spreads = np.zeros(ncomp, dtype=np.float64)
    lap_row = 0.0
    for c in range(ncomp):
        nodes = np.flatnonzero(labels == c)
        if nodes.size == 0:
            continue
        local = {int(node): k for k, node in enumerate(nodes)}
        rows, cols, vals, edge_vals = [], [], [], []
        for i in nodes:
            for j in a[int(i)].indices:
                j = int(j)
                if j <= int(i) or labels[j] != c:
                    continue
                key = (int(i), j)
                w = w_lookup.get(key, 1.0)
                r, cc = local[int(i)], local[int(j)]
                rows.extend((r, cc)); cols.extend((cc, r)); vals.extend((w, w))
                edge_vals.append(orth_lookup.get(key, 0.0))
        if not vals:
            continue
        wmat = sparse.csr_matrix((vals, (rows, cols)), shape=(nodes.size, nodes.size))
        lmat = (sparse.diags(np.asarray(wmat.sum(axis=1)).ravel()) - wmat).toarray()
        lmat = 0.5 * (lmat + lmat.T)
        lap_row = max(lap_row, float(np.max(np.abs(lmat.sum(axis=1)))))
        values, vectors = np.linalg.eigh(lmat)
        values = np.maximum(np.asarray(values, dtype=np.float64), 0.0)
        if values.size < 2 or float(values[-1]) <= EPS:
            continue
        spread = float(np.std(np.asarray(edge_vals, dtype=np.float64)))
        beta = spread / (1.0 + spread) if spread > 0 else 0.0
        betas[c] = beta
        spreads[c] = spread
        if beta <= EPS:
            continue
        uc = _sign_fix(np.asarray(vectors[:, -1], dtype=np.float64))
        u[nodes] = uc
        beta_item[nodes] = beta
    orth = np.asarray(cal["orth"], dtype=np.float64)
    dsum = degree[cal["edges"][:, 0]] + degree[cal["edges"][:, 1]]
    if len(orth) and len(np.unique(cal["weights"])) > 1 and len(np.unique(dsum)) > 1:
        rho = float(spearmanr(cal["weights"], dsum).correlation)
    else:
        rho = 0.0
    if not np.isfinite(rho):
        rho = 0.0
    return {
        "u": u, "beta_item": beta_item, "valid": valid, "components": int(ncomp),
        "component_labels": labels, "betas": betas, "spreads": spreads,
        "laplacian_row_sum_max": lap_row, "rho_w_degree": rho,
        "scale": float(cal["scale"]), "edge_count": int(cal["n_edges"]),
    }


def shape_target(graph_path: Path, *, calibration: dict | None = None) -> dict:
    cal = edge_curvatures(graph_path) if calibration is None else calibration
    return _component_shape(cal)


def component_means(residual, target: dict, item_ids=None) -> np.ndarray:
    """Exact P0_C means of u_C(i) * r_i over full components."""
    import torch
    r = residual if torch.is_tensor(residual) else torch.as_tensor(residual)
    n = r.shape[0]
    u = torch.as_tensor(target["u"], dtype=r.dtype, device=r.device)
    labels = target["component_labels"]
    modulated = u[:, None] * r
    out = torch.zeros_like(r)
    for c in range(target["components"]):
        idx = np.flatnonzero(labels == c)
        if idx.size:
            out[idx] = modulated[idx].mean(dim=0, keepdim=True)
    return out


def delta_target(residual, target: dict, component_mean=None, item_ids=None) -> "torch.Tensor":
    """Per-item rank-32 Delta_i = beta_C * P0_C[u_C(i) * r_i]."""
    import torch
    r = residual if torch.is_tensor(residual) else torch.as_tensor(residual)
    ids = None if item_ids is None else torch.as_tensor(item_ids, dtype=torch.long, device=r.device)
    u = torch.as_tensor(target["u"], dtype=r.dtype, device=r.device)
    beta = torch.as_tensor(target["beta_item"], dtype=r.dtype, device=r.device)
    labels = target["component_labels"]
    if ids is not None:
        u, beta = u[ids], beta[ids]
    modulated = u[:, None] * r
    if component_mean is None:
        mean = component_means(r, target)
    else:
        mean = component_mean if torch.is_tensor(component_mean) else torch.as_tensor(component_mean, dtype=r.dtype, device=r.device)
    delta = beta[:, None] * (modulated - mean)
    if ids is None:
        valid_np = target["valid"]
    else:
        valid_np = target["valid"][ids.detach().cpu().numpy()]
    valid = torch.as_tensor(valid_np, dtype=torch.bool, device=r.device)
    delta = torch.where(valid[:, None], delta, torch.zeros_like(delta))
    return delta


def shape_loss(head, residual, target_delta, valid, *, weight: float = 1.0, delta: float = 1.0):
    import torch
    if float(weight) == 0.0:
        return residual.sum() * 0.0
    prediction = head(residual)
    valid = valid.to(dtype=torch.bool)
    if not bool(valid.any()):
        return prediction.sum() * 0.0
    diff = prediction[valid] - target_delta[valid]
    absolute = diff.abs()
    huber = torch.where(absolute <= delta, 0.5 * diff * diff, absolute - 0.5 * delta)
    return float(weight) * huber.mean()


def graph_coordinate_loss(head, residual, target_delta, valid, *, weight: float = 1.0, delta: float = 1.0):
    """Owner-corrected name: the head reads only the residual stream."""
    return shape_loss(head, residual, target_delta, valid, weight=weight, delta=delta)


def build_head(input_dim: int = 32, output_dim: int = 32):
    import torch.nn as nn
    head = nn.Linear(int(input_dim), int(output_dim), bias=True)
    nn.init.xavier_normal_(head.weight)
    nn.init.zeros_(head.bias)
    return head


def half_split_components(target: dict, *, salt: str = "issue1148") -> dict:
    """Deterministic component hash split for the future same-run half control.

    Components are assigned by the byte hash of their lowest item id; the
    resulting ``component_arm`` is 0 (true-Delta) or 1 (permuted-Delta).
    This is a contract utility only; no training is run in this issue.
    """
    labels = np.asarray(target["component_labels"], dtype=np.int64)
    arms = np.full(int(target["components"]), -1, dtype=np.int64)
    item_arm = np.full(labels.size, -1, dtype=np.int64)
    for c in range(int(target["components"])):
        idx = np.flatnonzero(labels == c)
        if idx.size == 0:
            continue
        key = f"{salt}:{int(idx.min())}".encode()
        arm = int(hashlib.sha256(key).digest()[0] & 1)
        arms[c] = arm
        item_arm[idx] = arm
    if np.any(arms < 0):
        raise ValueError("every component must receive an arm")
    return {"component_arm": arms, "item_arm": item_arm}
