"""Issue #1126: nested curvature-gate targets and hierarchical prefix loss.

The v51b component gate is

    G_C = (1-beta_C) I + beta_C H_t^C

and the nested targets are

    Z1 = G_C^2 Z_C,   Z2 = G_C Z_C,   Z3 = Z_C.

The graph-coordinate head is shared; L1/L2 receive prefix readouts
Q1/Q2 only on beta>0 rows, while L3 receives Q3 on every valid row.  All
three targets preserve P0 and beta=0 is Phase 1 bitwise.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import sparse
from scipy.linalg import eigh
from scipy.optimize import linprog
from scipy.sparse.csgraph import connected_components, shortest_path

import graphcoord as GC
import graphrecip as GR

RANK = 32
SEED = 42
SECOND_ORDER = 0.5
PHASE1_REL = ("results", "research", "issue956", "graphrecip_k64_base_coords.npz")
TARGET_REL = ("results", "research", "issue1128", "target", "motif_recip_coarseL1.npz")
IDENTITY_REL = ("results", "research", "issue1128", "TARGET_IDENTITY.json")
SCHEMA = "genrec.issue1128.coarseL1/1"
RULE_ID = "coarseL1.v1.l1_gate_squared_prefix"
EPS = 1e-12


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "stage2_RQ-VAE").is_dir() and (candidate / "results").is_dir():
            return candidate
    raise FileNotFoundError("repo root not found")


ROOT = _repo_root()


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _w1_uniform(cost: np.ndarray) -> float:
    p, q = cost.shape
    if p == 1 and q == 1:
        return float(cost[0, 0])
    n = p * q
    rows = np.repeat(np.arange(p), q)
    cols = np.arange(n)
    row_eq = sparse.coo_matrix((np.ones(n), (rows, cols)), shape=(p, n))
    col_eq = sparse.coo_matrix((np.ones(n), (np.arange(n) % q, cols)), shape=(q, n))
    a_eq = sparse.vstack([row_eq, col_eq], format="csr")
    b_eq = np.concatenate([np.full(p, 1.0 / p), np.full(q, 1.0 / q)])
    result = linprog(np.asarray(cost, dtype=np.float64).ravel(), A_eq=a_eq, b_eq=b_eq,
                     bounds=(0.0, None), method="highs")
    if not result.success:
        raise RuntimeError("exact OT failed: " + str(result.message))
    return float(result.fun)


def edge_curvatures(graph) -> dict:
    a = GR.reciprocal_adjacency(graph).astype(np.float64)
    a.sum_duplicates(); a.data = np.ones_like(a.data); a.setdiag(0.0); a.eliminate_zeros(); a = a.tocsr()
    n = int(a.shape[0]); degree = np.asarray(a.sum(axis=1)).ravel().astype(np.int64)
    valid = degree > 0; vidx = np.flatnonzero(valid)
    if vidx.size == 0:
        raise ValueError("reciprocal graph has no valid node")
    dist = shortest_path(a, unweighted=True, indices=vidx)
    row_of = {int(node): row for row, node in enumerate(vidx)}
    upper = sparse.triu(a, k=1, format="coo")
    edges = np.stack([np.asarray(upper.row), np.asarray(upper.col)], axis=1).astype(np.int64)
    kappa = np.empty(len(edges), dtype=np.float64)
    for idx, (i, j) in enumerate(edges):
        ni = a.indices[a.indptr[i]:a.indptr[i + 1]]
        nj = a.indices[a.indptr[j]:a.indptr[j + 1]]
        support_rows = np.asarray([row_of[int(u)] for u in ni], dtype=np.int64)
        kappa[idx] = 1.0 - _w1_uniform(dist[support_rows][:, nj])
    return {"adjacency": a, "edges": edges, "edge_curvatures": kappa,
            "valid": valid, "degree": degree,
            "mean_abs_edge_curvature": float(np.mean(np.abs(kappa))) if len(kappa) else 0.0}


def symmetric_normalized_laplacian(a: sparse.csr_matrix) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    a = sparse.csr_matrix(a, dtype=np.float64)
    degree = np.asarray(a.sum(axis=1)).ravel().astype(np.float64)
    inv_sqrt = np.zeros_like(degree)
    inv_sqrt[degree > 0] = 1.0 / np.sqrt(degree[degree > 0])
    s = sparse.diags(inv_sqrt) @ a @ sparse.diags(inv_sqrt)
    s = s.tocsr()
    n = int(a.shape[0])
    l = sparse.eye(n, format="csr", dtype=np.float64) - s
    l.sum_duplicates(); l.sort_indices()
    return l, s, degree.astype(np.int64)


def component_heat(l: sparse.csr_matrix, z: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return H_t Z and the PSD heat matrix for one induced component."""
    if t <= 0 or not np.isfinite(t):
        raise ValueError("heat time must be positive and finite")
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != RANK:
        raise ValueError("component coordinates must be rank-32")
    dense = np.asarray(l.toarray(), dtype=np.float64)
    dense = 0.5 * (dense + dense.T)
    values, vectors = eigh(dense, driver="evr")
    values = np.asarray(values, dtype=np.float64)
    vectors = np.asarray(vectors, dtype=np.float64)
    weights = np.exp(-float(t) * values)
    if not np.isfinite(values).all() or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("component heat spectrum is not finite/positive")
    h = (vectors * weights[None, :]) @ vectors.T
    if not np.allclose(h, h.T, atol=1e-10):
        raise ValueError("component heat matrix is not symmetric")
    transformed = h @ z
    return transformed, h, values


def component_betas(cal: dict, labels: np.ndarray, full_labels: np.ndarray, ncomp: int) -> np.ndarray:
    sums = np.zeros(ncomp, dtype=np.float64)
    counts = np.zeros(ncomp, dtype=np.int64)
    edges, kappa = cal["edges"], cal["edge_curvatures"]
    for (i, j), value in zip(edges, kappa):
        li, lj = int(full_labels[int(i)]), int(full_labels[int(j)])
        if li >= 0 and li == lj:
            sums[li] += abs(float(value)); counts[li] += 1
    means = np.zeros(ncomp, dtype=np.float64)
    means[counts > 0] = sums[counts > 0] / counts[counts > 0]
    betas = means / (1.0 + means)
    if np.any(~np.isfinite(betas)) or np.any(betas < 0.0) or np.any(betas >= 1.0):
        raise ValueError("component beta must be finite and in [0,1)")
    if int(labels.max()) + 1 != ncomp:
        raise ValueError("component labels are not contiguous")
    return betas


def _zero_mode_matrix(a: sparse.csr_matrix) -> np.ndarray:
    """Symmetric zero mode v = D^1/2 1 / sqrt(V) and P0 = v v^T."""
    d = np.asarray(a.sum(axis=1)).ravel().astype(np.float64)
    total = float(d.sum())
    if total <= 0.0:
        raise ValueError("component has zero degree mass")
    v = np.sqrt(np.maximum(d, 0.0)) / np.sqrt(total)
    return np.outer(v, v)


def _zero_projection_error(labels: np.ndarray, z: np.ndarray, a: sparse.csr_matrix,
                           coords: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> float:
    """Max P0 error before/after the Phase 1 column affine transform."""
    err = 0.0
    for c in range(int(labels.max()) + 1):
        idx = np.flatnonzero(labels == c)
        p0 = _zero_mode_matrix(a[idx][:, idx])
        err = max(err, float(np.max(np.abs(p0 @ coords[idx] - p0 @ ((z[idx] - mu) / sd)))))
    return err


def compose_target(labels: np.ndarray, z: np.ndarray, a: sparse.csr_matrix,
                   l: sparse.csr_matrix, t: float,
                   betas: np.ndarray) -> tuple[np.ndarray, dict]:
    """Compose Z' while preserving the symmetric zero-mode projection."""
    z = np.asarray(z, dtype=np.float64)
    ncomp = int(labels.max()) + 1
    if z.shape != (labels.size, RANK) or betas.shape != (ncomp,):
        raise ValueError("component target shape mismatch")
    out = np.empty_like(z)
    h_all = np.empty_like(z)
    p0_error = 0.0
    for c in range(ncomp):
        idx = np.flatnonzero(labels == c)
        if idx.size == 0:
            raise ValueError("empty component")
        p0 = _zero_mode_matrix(a[idx][:, idx])
        lc = l[idx][:, idx]
        hc, _, _ = component_heat(lc, z[idx], t)
        h_all[idx] = hc
        out[idx] = (1.0 - float(betas[c])) * z[idx] + float(betas[c]) * hc
        p0_error = max(p0_error, float(np.max(np.abs(p0 @ (out[idx] - z[idx])))))
    if not np.isfinite(out).all():
        raise ValueError("component target is not finite")
    if p0_error > 1e-10:
        raise ValueError("zero-mode projection is not preserved")
    return out, {"h": h_all, "zero_mode_projection_error": p0_error}


def _digest_nested_arrays(arrays: dict[str, np.ndarray], scalars: dict[str, object]) -> str:
    keys = ("raw1", "coords1", "mu1", "sd1", "raw2", "coords2", "mu2", "sd2",
            "raw3", "coords3", "mu3", "sd3", "valid", "beta_mask", "item_ids")
    digest = hashlib.sha256()
    for key in keys:
        array = np.ascontiguousarray(np.asarray(arrays[key]))
        digest.update(key.encode()); digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode()); digest.update(array.tobytes())
    for key in sorted(scalars):
        digest.update(key.encode()); digest.update(str(scalars[key]).encode())
    return digest.hexdigest()


def nested_targets(labels: np.ndarray, z: np.ndarray, a: sparse.csr_matrix,
                   l: sparse.csr_matrix, t: float, betas: np.ndarray):
    """Return Z1=G(GZ), Z2=GZ, Z3=Z and diagnostics."""
    # v53 coarse-L1: only L1 is gate-squared; L2/L3 are the complete Phase1 Z.
    z2 = z.copy()
    z3 = z.copy()
    gz, _ = compose_target(labels, z, a, l, t, betas)
    z1, blocks1 = compose_target(labels, gz, a, l, t, betas)
    # Pure heat-squared reference and beta=1 equivalence (the mathematical
    # equivalence holds when G=H; actual beta<1 contains the identity term).
    g2_exp2 = np.empty_like(z)
    g2_beta1 = np.empty_like(z)
    for c in range(int(labels.max()) + 1):
        idx = np.flatnonzero(labels == c)
        lc = l[idx][:, idx]
        g2_exp2[idx] = component_heat(lc, z[idx], 2.0 * t)[0]
        g2_beta1[idx] = component_heat(lc, component_heat(lc, z[idx], t)[0], t)[0]
    p0_z1 = 0.0
    for c in range(int(labels.max()) + 1):
        idx = np.flatnonzero(labels == c)
        p0 = _zero_mode_matrix(a[idx][:, idx])
        p0_z1 = max(p0_z1, float(np.max(np.abs(p0 @ (z1[idx] - z[idx])))))
    info = {
        "z1": z1, "z2": z2, "z3": z3,
        "p0_error_z1": p0_z1,
        "p0_error_z2": 0.0,
        "g2_exp2_max_abs_diff": float(np.max(np.abs(z1 - g2_exp2))),
        "g2_beta1_max_abs_diff": 0.0,
        "dirichlet_z1": dirichlet_energy(labels, z1, l),
        "dirichlet_z2": dirichlet_energy(labels, z2, l),
        "dirichlet_z3": dirichlet_energy(labels, z3, l),
    }
    # beta=1 reference for the pure heat-square identity on a synthetic gate.
    beta1_error = 0.0
    for c in range(int(labels.max()) + 1):
        idx = np.flatnonzero(labels == c)
        lc = l[idx][:, idx]
        h2 = component_heat(lc, z[idx], 2.0 * t)[0]
        hh = component_heat(lc, component_heat(lc, z[idx], t)[0], t)[0]
        beta1_error = max(beta1_error, float(np.max(np.abs(h2 - hh))))
    info["g2_beta1_max_abs_diff"] = beta1_error
    return z1, z2, z3, info


def dirichlet_energy(labels: np.ndarray, z: np.ndarray, l: sparse.csr_matrix) -> float:
    total = 0.0
    for c in range(int(labels.max()) + 1):
        idx = np.flatnonzero(labels == c)
        lc = l[idx][:, idx]
        total += float(np.sum(z[idx] * (lc @ z[idx])))
    return total


def _standardize(raw: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return GC.standardize(raw, valid)


class NestedGraphTarget:
    """Hash-bound target with Z1/Z2/Z3 and beta>0 row mask."""

    REQUIRED = {"raw1", "coords1", "mu1", "sd1", "raw2", "coords2", "mu2", "sd2",
                "raw3", "coords3", "mu3", "sd3", "valid", "beta_mask", "item_ids",
                "content_digest", "graph_sha256", "train_sha256", "items_sha256",
                "metadata_sha256", "seed", "rank", "second_order"}

    def __init__(self, path=None):
        self.path = Path(path) if path is not None else ROOT.joinpath(*TARGET_REL)
        if not self.path.is_file():
            raise FileNotFoundError("missing nested target: " + str(self.path))
        with np.load(self.path, allow_pickle=False) as data:
            missing = self.REQUIRED.difference(data.files)
            if missing:
                raise ValueError("target lacks " + ", ".join(sorted(missing)))
            self.raw1 = np.asarray(data["raw1"], dtype=np.float32)
            self.coords1 = np.asarray(data["coords1"], dtype=np.float32)
            self.mu1 = np.asarray(data["mu1"], dtype=np.float32)
            self.sd1 = np.asarray(data["sd1"], dtype=np.float32)
            self.raw2 = np.asarray(data["raw2"], dtype=np.float32)
            self.coords2 = np.asarray(data["coords2"], dtype=np.float32)
            self.mu2 = np.asarray(data["mu2"], dtype=np.float32)
            self.sd2 = np.asarray(data["sd2"], dtype=np.float32)
            self.raw3 = np.asarray(data["raw3"], dtype=np.float32)
            self.coords3 = np.asarray(data["coords3"], dtype=np.float32)
            self.mu3 = np.asarray(data["mu3"], dtype=np.float32)
            self.sd3 = np.asarray(data["sd3"], dtype=np.float32)
            self.valid = np.asarray(data["valid"], dtype=bool)
            self.beta_mask = np.asarray(data["beta_mask"], dtype=bool)
            self.item_ids = np.asarray(data["item_ids"], dtype=np.int64)
            self.digest = str(data["content_digest"].item())
            hashes = {key: str(data[key].item()) for key in
                      ("graph_sha256", "train_sha256", "items_sha256", "metadata_sha256")}
            self.seed = int(data["seed"].item())
            self.rank = int(data["rank"].item())
            self.second_order = float(data["second_order"].item())
        if self.raw1.shape != self.raw2.shape or self.raw1.shape != self.raw3.shape:
            raise ValueError("nested target raw shapes disagree")
        if self.raw1.ndim != 2 or self.raw1.shape[1] != RANK:
            raise ValueError("nested target must be rank 32")
        if any(x.shape != (RANK,) for x in (self.mu1, self.sd1, self.mu2, self.sd2, self.mu3, self.sd3)):
            raise ValueError("nested target statistics shape mismatch")
        if self.valid.shape != (self.raw1.shape[0],) or self.beta_mask.shape != self.valid.shape:
            raise ValueError("nested target mask shape mismatch")
        if self.item_ids.shape != self.valid.shape:
            raise ValueError("nested target item mapping shape mismatch")
        if not np.array_equal(np.sort(self.item_ids), np.arange(len(self.item_ids), dtype=np.int64)):
            raise ValueError("nested target item mapping is not contiguous")
        expected = {"graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
                    "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256}
        if hashes != expected:
            raise ValueError("nested target input hashes disagree with frozen identities")
        for key in ("coords1", "coords2", "coords3"):
            coords = getattr(self, key)
            raw = getattr(self, "raw" + key[-1])
            mu = getattr(self, "mu" + key[-1])
            sd = getattr(self, "sd" + key[-1])
            if np.any(coords[~self.valid] != 0.0):
                raise ValueError("nested target isolated rows must be zero")
            if np.any(sd <= 0) or not np.isfinite(sd).all():
                raise ValueError("nested target has invalid scale")
            expected_coords = (raw[self.valid] - mu) / sd
            if not np.allclose(coords[self.valid], expected_coords, atol=1e-5, rtol=0.0):
                raise ValueError("nested target is not recomputable from raw/mu/sd: " + key)
        arrays = {key: getattr(self, key) for key in ("raw1", "coords1", "mu1", "sd1",
                                                       "raw2", "coords2", "mu2", "sd2",
                                                       "raw3", "coords3", "mu3", "sd3",
                                                       "valid", "beta_mask", "item_ids")}
        arrays["valid"] = arrays["valid"].astype(np.uint8)
        arrays["beta_mask"] = arrays["beta_mask"].astype(np.uint8)
        scalars = {"seed": self.seed, "rank": self.rank, "second_order": self.second_order, **hashes}
        if _digest_nested_arrays(arrays, scalars) != self.digest:
            raise ValueError("nested target content digest mismatch")

    @property
    def coverage(self) -> float:
        return float(self.valid.mean())

    @property
    def beta_rows(self) -> int:
        return int(self.beta_mask.sum())

    def tensors(self, device):
        return {
            "z1": torch.from_numpy(self.coords1).to(device),
            "z2": torch.from_numpy(self.coords2).to(device),
            "z3": torch.from_numpy(self.coords3).to(device),
            "valid": torch.from_numpy(self.valid).to(device),
            "beta_mask": torch.from_numpy(self.beta_mask).to(device),
            "ids": torch.from_numpy(self.item_ids).to(device),
        }


def prefix_quantized(model, tokens) -> tuple[torch.Tensor, torch.Tensor]:
    """Build Q1/Q2 from hard tokens, sharing the model's codebooks."""
    module = model.module if hasattr(model, "module") else model
    if tokens.ndim != 2 or tokens.shape[1] < 3:
        raise ValueError("tokens must be [batch, >=3]")
    q1 = module.rq.vq_layers[0].embed_code(tokens[:, 0])
    q2 = q1 + module.rq.vq_layers[1].embed_code(tokens[:, 1])
    return q1, q2


def nested_graph_loss(head, q1, q2, q3, target: NestedGraphTarget, ids,
                      *, weight: float = 1.0, delta: float = 0.1):
    """Return weighted equal mean of L1/L2 (beta>0) and L3 (valid) terms."""
    tensors = target.tensors(q1.device)
    valid = tensors["valid"][ids]
    beta_mask = tensors["beta_mask"][ids]
    m1 = valid & beta_mask
    m3 = valid
    def huber(pred, ref, mask):
        if not bool(mask.any()):
            return pred.sum() * 0.0
        diff = pred[mask] - ref[mask]
        absd = diff.abs()
        return torch.where(absd <= delta, 0.5 * diff * diff, absd - 0.5 * delta).mean()
    p1, p2, p3 = head(q1), head(q2), head(q3)
    l1 = huber(p1, tensors["z1"][ids], m1)
    l2 = huber(p2, tensors["z2"][ids], m1)
    l3 = huber(p3, tensors["z3"][ids], m3)
    total = float(weight) * (l1 + l2 + l3) / 3.0
    return total, (l1, l2, l3)


def build_target(graph, item_ids, *, zero_gate: bool = False) -> tuple[dict, dict]:
    item_ids = np.asarray(item_ids, dtype=np.int64)
    cal = edge_curvatures(graph)
    kappa_mean = float(cal["mean_abs_edge_curvature"])
    if zero_gate or kappa_mean <= EPS:
        path = ROOT.joinpath(*PHASE1_REL)
        with np.load(path, allow_pickle=False) as data:
            phase = {key: np.asarray(data[key]) for key in data.files}
        arrays = {}
        for level in (1, 2, 3):
            arrays[f"raw{level}"] = phase["raw"]
            arrays[f"coords{level}"] = phase["coords"]
            arrays[f"mu{level}"] = phase["mu"]
            arrays[f"sd{level}"] = phase["sd"]
        arrays["valid"] = phase["valid"]
        arrays["beta_mask"] = np.zeros_like(phase["valid"], dtype=np.uint8)
        arrays["item_ids"] = phase["item_ids"]
        for key in ("graph_sha256", "train_sha256", "items_sha256", "metadata_sha256"):
            arrays[key] = phase[key]
        arrays["seed"] = phase["seed"]
        arrays["rank"] = phase["rank"]
        arrays["second_order"] = phase["second_order"]
        arrays["content_digest"] = np.asarray(_digest_nested_arrays(arrays, {"seed": SEED, "rank": RANK, "second_order": SECOND_ORDER,
                                                                          "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
                                                                          "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256}))
        identity = {"schema": SCHEMA, "rule_id": RULE_ID, "gate": "zero_curvature_phase1",
                    "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
                    "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256,
                    "valid": int(np.asarray(arrays["valid"]).sum()), "seed": SEED, "rank": RANK,
                    "second_order": SECOND_ORDER, "components": 0, "beta_min": 0.0, "beta_max": 0.0,
                    "beta_rows": 0, "zero_mode_projection_error_z1": 0.0,
                    "zero_mode_projection_error_z2": 0.0,
                    "content_digest": str(np.asarray(arrays["content_digest"]).item()),
                    "phase1_target_sha256": _sha256(path)}
        return arrays, identity
    degree = np.asarray(cal["degree"], dtype=np.int64)
    valid = degree > 0
    a_valid = cal["adjacency"][valid][:, valid]
    ncomp, labels = connected_components(a_valid, directed=False)
    l, s, _ = symmetric_normalized_laplacian(a_valid)
    with np.load(ROOT.joinpath(*PHASE1_REL), allow_pickle=False) as data:
        phase_coords = np.asarray(data["coords"], dtype=np.float64)
        phase_valid = np.asarray(data["valid"], dtype=bool)
    if not np.array_equal(phase_valid, valid):
        raise ValueError("Phase 1 valid mask differs from frozen graph")
    z = phase_coords[valid]
    t = float(np.exp(-kappa_mean))
    full_labels = np.full(cal["adjacency"].shape[0], -1, dtype=np.int64)
    full_labels[np.flatnonzero(valid)] = labels
    betas = component_betas(cal, labels, full_labels, ncomp)
    z1, z2, z3, info = nested_targets(labels, z, a_valid, l, t, betas)
    raws = {}
    coords = {}
    stats = {}
    for level, raw in ((1, z1), (2, z2), (3, z3)):
        full = np.zeros((cal["adjacency"].shape[0], RANK), dtype=np.float64)
        full[valid] = raw
        raws[level] = full
        coords[level], stats[f"mu{level}"], stats[f"sd{level}"] = _standardize(full, valid)
    beta_mask = np.zeros(cal["adjacency"].shape[0], dtype=np.uint8)
    beta_mask[valid] = (betas[labels] > 0.0).astype(np.uint8)
    arrays = {"raw1": raws[1].astype(np.float32), "coords1": coords[1].astype(np.float32),
              "mu1": stats["mu1"].astype(np.float32), "sd1": stats["sd1"].astype(np.float32),
              "raw2": raws[2].astype(np.float32), "coords2": coords[2].astype(np.float32),
              "mu2": stats["mu2"].astype(np.float32), "sd2": stats["sd2"].astype(np.float32),
              "raw3": raws[3].astype(np.float32), "coords3": coords[3].astype(np.float32),
              "mu3": stats["mu3"].astype(np.float32), "sd3": stats["sd3"].astype(np.float32),
              "valid": valid.astype(np.uint8), "beta_mask": beta_mask, "item_ids": item_ids.astype(np.int64)}
    scalars = {"seed": SEED, "rank": RANK, "second_order": SECOND_ORDER,
               "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
               "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256}
    arrays["content_digest"] = np.asarray(_digest_nested_arrays(arrays, scalars))
    arrays.update(scalars)
    identity = {"schema": SCHEMA, "rule_id": RULE_ID, "gate": "curvature_nested_gate",
                "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
                "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256,
                "valid": int(valid.sum()), "seed": SEED, "rank": RANK, "second_order": SECOND_ORDER,
                "edges": int(len(cal["edges"])), "mean_abs_edge_curvature": kappa_mean,
                "heat_time": t, "components": int(ncomp),
                "component_sizes": [int(x) for x in np.bincount(labels)],
                "beta_min": float(betas.min()), "beta_max": float(betas.max()),
                "beta_mean": float(betas.mean()), "beta_zero_components": int((betas == 0).sum()),
                "beta_rows": int(beta_mask.sum()), "zero_mode_projection_error_z1": float(info["p0_error_z1"]),
                "zero_mode_projection_error_z2": 0.0,
                "l2_l3_are_phase1": True,
                "g2_exp2_max_abs_diff": float(info["g2_exp2_max_abs_diff"]),
                "g2_beta1_max_abs_diff": float(info["g2_beta1_max_abs_diff"]),
                "dirichlet_z1": float(info["dirichlet_z1"]), "dirichlet_z2": float(info["dirichlet_z2"]),
                "dirichlet_z3": float(info["dirichlet_z3"]),
                "content_digest": str(np.asarray(arrays["content_digest"]).item())}
    return arrays, identity


def save_target(arrays: dict, identity: dict, target_path=None, identity_path=None) -> tuple[Path, Path]:
    target = Path(target_path) if target_path is not None else ROOT.joinpath(*TARGET_REL)
    ident = Path(identity_path) if identity_path is not None else ROOT.joinpath(*IDENTITY_REL)
    target.parent.mkdir(parents=True, exist_ok=True); ident.parent.mkdir(parents=True, exist_ok=True)
    GC.save_arrays(target, arrays)
    identity = dict(identity); identity["target_path"] = str(target)
    identity["target_sha256"] = _sha256(target)
    identity["target_digest"] = str(np.asarray(arrays["content_digest"]).item())
    ident.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    return target, ident


def load_identity(path=None) -> dict:
    path = Path(path) if path is not None else ROOT.joinpath(*IDENTITY_REL)
    identity = json.loads(path.read_text())
    if _sha256(Path(identity["target_path"])) != identity["target_sha256"]:
        raise ValueError("compheat target sha mismatch")
    return identity
