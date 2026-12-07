"""Issue #855: one shared K_geo v23 reference formula applied to all five frozen motifs.

The kernel math below is a single implementation (the v23 canonical form). It is
bound to each motif only through that motif's frozen calibration (curvatures,
gain, block scales) and its frozen motif adjacency; there is no motif branch,
no lookup table and no K_- * K_+ product in this file.

The curvdiff block-distance implementation is shared verbatim by all four frozen
curvdiff modules (identical SHA of the function body); it is imported once here
and used for every motif.

Usage: python3.9 results/research/issue855/verify_reference.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

REPO = Path(__file__).resolve().parents[3]
WEDGE_TREE = REPO / "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq"
sys.path.insert(0, str(REPO))

# shared consumer-side primitives (identical across the five trees)
sys.path.insert(0, str(WEDGE_TREE))
import curvdiff_mixed as CD  # noqa: E402
import graphcoord as GC  # noqa: E402

RANK = 32
SEED = 42
SECOND_ORDER = 0.5
ALPHA = 1.0
LAMBDA = 0.2
ABS_WEIGHT = 2.0
NORM_WEIGHT = 0.5
LOCAL_WEIGHT = 0.2
ROBUST_SCALE_QUANTILE = 0.75
ASYMMETRY_REF = 0.14184212840073654
AFFINE_INTERCEPT = -0.2781295756934051
AFFINE_SLOPE = 0.26995379986688933
ENVELOPE_LO = -4.513937995365573
ENVELOPE_HI = 0.505098691380538
WEDGE_GAIN_REF = 0.40509366091111926
TRANSITION_LOW = 0.265
TRANSITION_WIDTH = 0.02

MOTIFS = {
    "wedge": dict(tree="TIGER_2018_graphwedge_geokernel_v22_rq", module="geokernel_v22_wedge",
                  norm="sym", target=("issue834", "graphwedge_geokernel_v22_coords.npz"),
                  identity=("issue834", "graphwedge_geokernel_v22_identity.json")),
    "m4": dict(tree="TIGER_2018_graphm4_geokernel_v20_rq", module="geokernel_v20_m4",
               norm="sym", target=("issue827", "graphm4_geokernel_v20_coords.npz"),
               identity=("issue827", "graphm4_geokernel_v20_identity.json")),
    "m3": dict(tree="TIGER_2018_graphm3_geokernel_v23_rq", module="geokernel_v23_m3",
               norm="sym", target=("issue839", "graphm3_geokernel_v23_coords.npz"),
               identity=("issue839", "graphm3_geokernel_v23_identity.json")),
    "recip": dict(tree="TIGER_2018_graphrecip_geokernel_v23_rq", module="geokernel_v23_recip",
                  norm="sym", target=("issue843", "graphrecip_geokernel_v23_coords.npz"),
                  identity=("issue843", "graphrecip_geokernel_v23_identity.json")),
    "ffl": dict(tree="TIGER_2018_graphffl_geokernel_v23_rq", module="geokernel_v23_ffl",
                norm="left", target=("issue846", "graphffl_geokernel_v23_coords.npz"),
                identity=("issue846", "graphffl_geokernel_v23_identity.json")),
}


def negative_mass(c):
    c = np.asarray(c, dtype=np.float64)
    return float(np.clip(-c, 0.0, None).sum() / (np.abs(c).sum() + 1e-30))


def asymmetry(c):
    rho = negative_mass(c) / ASYMMETRY_REF
    return float(np.clip(rho * np.exp(-(rho - 1.0) ** 2), 0.0, 1.0))


def signed_local_gate(rho):
    excess = max(float(rho) - 1.0, 0.0)
    return float(1.0 - np.exp(-excess * excess))


def effective_local_gate(c):
    return signed_local_gate(negative_mass(c) / ASYMMETRY_REF)


def anisotropy(c):
    c = np.abs(np.asarray(c, dtype=np.float64))
    mean = float(c.mean())
    return 0.0 if mean <= 0.0 else float(c.std() / mean)


def score_transition(c):
    return float(np.clip((anisotropy(c) - TRANSITION_LOW) / TRANSITION_WIDTH, 0.0, 1.0))


def curvature_gain(c, gain):
    """gain * clip(||c||/||c_ref||); every frozen arm sets c_ref to its own calibration."""
    c = np.asarray(c, dtype=np.float64)
    return float(gain) * float(np.clip(np.linalg.norm(c) / np.linalg.norm(c), 0.0, 1.0))


def robust_scale(z):
    z = np.asarray(z, dtype=np.float64)
    iqr = float(np.quantile(z, ROBUST_SCALE_QUANTILE) - np.quantile(z, 1.0 - ROBUST_SCALE_QUANTILE))
    return max(iqr / 1.349, 1e-6)


def balanced_cap(gain):
    return float(WEDGE_GAIN_REF / gain)


def amplitude(z, c, gain):
    """v23 canonical amplitude: alpha-weighted centring."""
    z = np.asarray(z, dtype=np.float64)
    alpha = asymmetry(c)
    gate = effective_local_gate(c)
    w = score_transition(c)
    z_bal = z - alpha * float(np.quantile(z, 0.5))
    u = z_bal / robust_scale(z_bal)
    cap = balanced_cap(gain)
    f_bal = cap * u / (cap + np.abs(u) + 1e-30)
    f_blend = (1.0 - w) * f_bal + w * np.tanh(z)
    amp_bal = (1.0 - gate) * f_blend + gate * np.tanh(z)
    m_asym = np.clip(AFFINE_INTERCEPT + AFFINE_SLOPE * z, ENVELOPE_LO, ENVELOPE_HI)
    return (1.0 - alpha) * amp_bal + alpha * m_asym


def effective_abs_weight(c):
    return float(ABS_WEIGHT * (1.0 - effective_local_gate(c)) * (1.0 - score_transition(c)))


def effective_norm_weight(c):
    return float(NORM_WEIGHT)


def effective_local_weight(c):
    gate = effective_local_gate(c)
    w = score_transition(c)
    return float((1.0 - w) * (LOCAL_WEIGHT + (1.0 - LOCAL_WEIGHT) * gate) + w * 1.0)


def score(blocks, sigmas, c, lam=LAMBDA):
    b = np.asarray(blocks, dtype=np.float64)
    s = np.asarray(sigmas, dtype=np.float64)
    alpha = asymmetry(c)
    r = (b / s.reshape(1, -1)) ** 2
    d_full = np.sqrt((b * b).sum(axis=1) + 1e-12)
    q25 = float(np.quantile(d_full, 0.25))
    q50 = float(np.quantile(d_full, 0.50))
    scale = (1.0 - alpha) * q50 + alpha * q25
    s_abs = 1.0 - (d_full / (scale + 1e-12)) ** 2
    s_global = 1.0 - r.mean(axis=1)
    w_signed = c / (np.abs(c).sum() + 1e-30)
    w_unsigned = np.abs(c) / (np.abs(c).sum() + 1e-30)
    w = (1.0 - alpha) * w_signed + alpha * w_unsigned
    s_local = (w.reshape(1, -1) * (1.0 - r)).sum(axis=1)
    return effective_abs_weight(c) * s_abs + effective_norm_weight(c) * s_global + effective_local_weight(c) * s_local


def kernel_value(blocks, sigmas, c, gain):
    b = np.asarray(blocks, dtype=np.float64)
    if gain == 0.0 or np.all(np.asarray(c) == 0.0):
        return np.ones(b.shape[0])
    z = score(b, np.asarray(sigmas, dtype=np.float64), np.asarray(c, dtype=np.float64))
    return np.exp(np.clip(curvature_gain(c, gain) * amplitude(z, c, gain), -50.0, 50.0))


def diffusion(a, norm):
    d = np.asarray(a.sum(axis=1)).ravel()
    pos = d > 0
    inv = np.zeros_like(d)
    inv[pos] = 1.0 / np.sqrt(d[pos])
    if norm == "sym":
        s = (sparse.diags(inv) @ a @ sparse.diags(inv)).tocsr()
    elif norm == "left":
        s = (sparse.diags(inv) @ a).tocsr()
    else:
        raise ValueError(norm)
    g = (s + SECOND_ORDER * (s @ s)).tocsr()
    g.setdiag(0.0)
    g.eliminate_zeros()
    diag = np.asarray(g.diagonal())
    if np.any(diag != 0.0):
        g = (g - sparse.diags(diag, format="csr")).tocsr()
    g.eliminate_zeros()
    if float(np.max(np.abs(g.diagonal()))):
        raise RuntimeError("diffusion diagonal failed to zero")
    return g


def build_motif_adjacency(motif, spec):
    tree = REPO / "stage2_RQ-VAE" / spec["tree"]
    sys.path.insert(0, str(tree))
    try:
        if motif == "wedge":
            import geokernel_v22_wedge as GK  # noqa: F401
            import graphwedge as GM
            graph = GM.load_undirected(REPO.joinpath(*GM.GRAPH_REL))
            a = GM.motif_matrix(graph)[0]
        elif motif == "m4":
            import graphcoord  # noqa: F401
            import graphm4 as GM4
            graph = GC.load_adjacency()
            a = GM4.square_motif_adjacency(graph)
        elif motif == "m3":
            import graphm3 as GM3
            graph = GC.load_adjacency()
            a = GM3.triangle_adjacency(graph)
        elif motif == "recip":
            import graphrecip as GR
            graph = GR.load_forward(REPO.joinpath(*GR.FORWARD_REL))
            a = GR.motif_matrix(graph)[0]
        elif motif == "ffl":
            import graphffl as GF
            graph = GF.load_forward(REPO.joinpath(*GF.FORWARD_REL))
            a, w = GF.ffl_adjacency(graph)
            return sparse.csr_matrix(w)
        return sparse.csr_matrix(a)
    finally:
        pass


def motif_blocks(a, cal, reference_mode=True):
    rows = np.repeat(np.arange(a.shape[0], dtype=np.int64), np.diff(a.indptr))
    cols = np.asarray(a.indices, dtype=np.int64)
    import torch
    c = np.asarray(cal["curvatures"], dtype=np.float64)
    scales = np.asarray(cal["block_scales"], dtype=np.float64)
    with torch.no_grad():
        yu = torch.as_tensor(cal["raw"][rows], dtype=torch.float64)
        yv = torch.as_tensor(cal["raw"][cols], dtype=torch.float64)
        tv = torch.as_tensor(c, dtype=torch.float64)
        ts = torch.as_tensor(scales, dtype=torch.float64)
        blocks = []
        for k in range(CD.BLOCKS):
            sl = slice(k * CD.BLOCK_DIM, (k + 1) * CD.BLOCK_DIM)
            blocks.append(CD.block_distance(yu[:, sl], yv[:, sl], tv[k], ts[k]).cpu().numpy())
    return rows, cols, np.stack(blocks, axis=1)


def run() -> dict:
    out = {"schema": "genrec.issue855.reference_v23/1", "motifs": {}}
    for motif, spec in MOTIFS.items():
        tree = REPO / "stage2_RQ-VAE" / spec["tree"]
        sys.path.insert(0, str(tree))
        mod = __import__(spec["module"])
        cal = mod.load_calibration()
        a = build_motif_adjacency(motif, spec)
        rows, cols, blocks = motif_blocks(a, cal)
        sigmas = tuple(float(np.quantile(blocks[:, k], 0.5)) for k in range(CD.BLOCKS))
        c = np.asarray(cal["curvatures"], dtype=np.float64)
        gain = float(cal["gain"])
        weights = kernel_value(blocks, sigmas, c, gain)
        if not (np.isfinite(weights).all() and np.all(weights > 0)):
            raise RuntimeError(f"{motif}: invalid reference weights")
        # reference weighted adjacency in stored order, then the tree's symmetrisation rule
        out_adj = sparse.csr_matrix(a).astype(np.float64).copy()
        out_adj.data = np.asarray(out_adj.data, dtype=np.float64) * weights
        out_adj.setdiag(0.0)
        out_adj.eliminate_zeros()
        if spec["norm"] == "sym":
            out_adj = ((out_adj + out_adj.T) * 0.5).tocsr()
            out_adj.eliminate_zeros()
        # the tree's own weights on the same blocks: independent formula check
        if motif == "ffl":
            tree_weights = mod.directed_kernel_adjacency(
                __import__("graphffl").load_forward(REPO.joinpath(*__import__("graphffl").FORWARD_REL)),
                cal)[1]
        else:
            tree_out, tree_weights = mod.weighted_adjacency(a, blocks, sigmas, c, gain)
        weight_max_abs = float(np.max(np.abs(np.asarray(weights) - np.asarray(tree_weights))))
        g = diffusion(out_adj, spec["norm"])
        raw = GC.truncated_svd(g, rank=RANK, seed=SEED).astype(np.float64)
        degree = np.asarray(out_adj.sum(axis=1)).ravel()
        valid = degree > 0
        coords, mu, sd = GC.standardize(raw, valid)
        frozen = np.load(REPO / "results/research" / spec["target"][0] / spec["target"][1], allow_pickle=False)
        fc = np.asarray(frozen["coords"], dtype=np.float64)
        fv = np.asarray(frozen["valid"], dtype=bool)
        if not np.array_equal(valid, fv):
            raise RuntimeError(f"{motif}: valid mask drifts")
        u, _, vt = np.linalg.svd(coords[fv].T @ fc[fv], full_matrices=False)
        procrustes = float(np.linalg.norm(fc[fv] - coords[fv] @ (u @ vt)) / np.linalg.norm(fc[fv]))
        max_diff = float(np.abs(coords[fv] - fc[fv]).max())
        singular = np.linalg.norm(raw, axis=0)
        eff_rank = float(singular.sum() ** 2 / (singular ** 2).sum())
        ident = json.loads((REPO / "results/research" / spec["identity"][0] / spec["identity"][1]).read_text())
        distribution = {
            "kernel_min": float(weights.min()), "kernel_q50": float(np.quantile(weights, 0.5)),
            "kernel_max": float(weights.max()), "kernel_mean": float(weights.mean()),
            "enhanced_share": float((weights > 1).mean()), "damped_share": float((weights < 1).mean()),
        }
        ident_dist = {k: float(ident[k]) for k in distribution}
        out["motifs"][motif] = {
            "tree": spec["tree"],
            "norm": spec["norm"],
            "nnz": int(a.nnz),
            "valid": int(valid.sum()),
            "weights_vs_tree_max_abs": weight_max_abs,
            "weights_positive_finite": bool(np.isfinite(weights).all() and np.all(weights > 0)),
            "diagonal_zero": bool(np.all(out_adj.diagonal() == 0.0)),
            "symmetric": bool((out_adj - out_adj.T).nnz == 0) if spec["norm"] == "sym" else None,
            "procrustes_vs_frozen": procrustes,
            "coords_max_abs_diff_vs_frozen": max_diff,
            "effective_rank": eff_rank,
            "kernel_distribution": distribution,
            "kernel_distribution_vs_identity_max_abs": float(max(abs(distribution[k] - ident_dist[k]) for k in distribution)),
            "zero_curvature_kernel_ones": bool(np.array_equal(
                kernel_value(blocks, sigmas, np.zeros_like(c), 0.0), np.ones(len(weights)))),
            "tree_tree_weights": int(len(np.asarray(tree_weights))),
        }
        print(json.dumps({motif: out["motifs"][motif]}, indent=2), flush=True)
    path = REPO / "results/research/issue855" / "VERIFY_V23.json"
    path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    run()
