"""Issue #785 candidate maps: kernel marginals and target-coordinate Procrustes vs v5.

Read-only. Every candidate is a closed-form map of the frozen v5 score; the chosen on<s>e is
scored by the issue's own criteria (kernel quantiles, >10% divergence, sign agreement, and the
RANK=32 SVD Procrustes residual of the resulting target against the v5 target).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
V10 = ROOT / "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v10_rq"
V5 = ROOT / "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v5_rq"
sys.path.insert(0, str(V5))
sys.path.insert(0, str(V10))
import graphwedge as GW  # noqa: E402
import graphcoord as GC  # noqa: E402
import zero_diag as ZD  # noqa: E402
import geokernel_v10_wedge as K10  # noqa: E402
import geokernel_v5 as K5  # noqa: E402


def logistic(z, L, H, c, w):
    return L + (H - L) / (1.0 + np.exp(-(np.asarray(z) - c) / w))


def affine(z, a, b):
    return a + b * np.asarray(z)


def clip(z, a, b, lo, hi):
    return np.clip(a + b * np.asarray(z), lo, hi)


def procrustes(a, b):
    ac = a - a.mean(axis=0, keepdims=True)
    bc = b - b.mean(axis=0, keepdims=True)
    na, nb = np.linalg.norm(ac), np.linalg.norm(bc)
    u, s, vt = np.linalg.svd(bc.T @ ac)
    fitted = (s.sum() / nb ** 2) * bc @ (u @ vt)
    return {"scale": float(s.sum() / nb ** 2),
            "residual_frobenius": float(np.linalg.norm(ac - fitted) / na)}


def q(k):
    return {f"q{int(x*100):02d}": float(np.quantile(k, x)) for x in (0.05, 0.25, 0.5, 0.75, 0.95)}


def main() -> None:
    cal = K10.load_calibration()
    graph = GW.load_undirected(ROOT.joinpath(*GW.GRAPH_REL))
    item_ids = np.asarray(np.load(ROOT.joinpath(*GC.ITEMS_REL)), dtype=np.int64)
    a = GW.motif_matrix(graph)[0]
    _, _, blocks = K10._edge_block_distances(a, cal)
    c = np.asarray(cal["curvatures"], dtype=np.float64)
    gain = float(cal["gain"])
    sigmas = np.array([np.quantile(blocks[:, k], 0.5) for k in range(blocks.shape[1])])

    r = (blocks / sigmas.reshape(1, -1)) ** 2
    d_full = np.sqrt((blocks * blocks).sum(axis=1) + 1e-12)
    q25 = float(np.quantile(d_full, 0.25))
    s_abs = 1.0 - (d_full / q25) ** 2
    s_global = 1.0 - r.mean(axis=1)
    w = np.abs(c) / np.abs(c).sum()
    s_local = (w.reshape(1, -1) * (1.0 - r)).sum(axis=1)
    z = K10.ABS_WEIGHT * s_abs + K10.NORM_WEIGHT * s_global + 0.2 * s_local

    k5 = K5.kernel_value(blocks, sigmas, c, gain)
    y = np.log(k5) / gain
    env_lo, env_hi = float(y.min()), float(y.max())
    slope, intercept = np.polyfit(z, y, 1)

    e5 = np.load(ROOT / "results/research/issue751/graphwedge_geokernel_v5_coords.npz")
    v5_valid = np.asarray(e5["valid"], dtype=bool)
    v5_coords = np.asarray(e5["coords"], dtype=np.float64)

    candidates = {
        "v5_reference_lookup": None,
        "ls_logistic": ("logistic", (-4.9393866337207815, 1.0, -6.071179635405868, 4.708436129268912), 0.0),
        "anchor_logistic": ("logistic", (-6.987, 5.0, -2.51724, 10.19387), 0.0),
        "envelope_logistic": ("logistic", (-4.16879, 0.5051, -4.03617, 2.34966), 0.0),
        "affine_ls_clip": ("clip", (float(intercept), float(slope), env_lo, env_hi), 0.0),
    }
    out = {"schema": "genrec.issue785.candidates/1", "edges": int(len(z)),
           "env": {"lo": env_lo, "hi": env_hi}, "affine_ls": {"intercept": float(intercept), "slope": float(slope)},
           "candidates": {}}
    for name, spec in candidates.items():
        if spec is None:
            k = k5
        else:
            form, p, _ = spec
            m = logistic(z, *p) if form == "logistic" else clip(z, p[0], p[1], p[2], p[3])
            k = np.exp(gain * m)
        adj = a.copy()
        adj.data = np.asarray(adj.data, dtype=np.float64) * k
        adj.setdiag(0.0)
        adj.eliminate_zeros()
        adj = ((adj + adj.T) * 0.5).tocsr()
        adj.eliminate_zeros()
        arrays, _ = ZD.build_arrays(adj, item_ids, seed=42, rank=32)
        coords = np.asarray(arrays["coords"], dtype=np.float64)
        valid = np.asarray(arrays["valid"], dtype=bool) & v5_valid
        row = {
            "kernel": {"min": float(k.min()), "mean": float(k.mean()), "max": float(k.max()),
                       "enhanced_share": float((k > 1).mean()), **q(k)},
            "vs_v5": {"relative_gt_10pct": float((np.abs(k - k5) / np.maximum(k5, 1e-12) > 0.10).mean()),
                      "sign_agreement": float((np.sign(k - 1) == np.sign(k5 - 1)).mean())},
            "procrustes_vs_v5": procrustes(v5_coords[valid], coords[valid]),
            "target_digest": str(arrays["content_digest"]),
            "valid": int(np.asarray(arrays["valid"], dtype=bool).sum()),
        }
        out["candidates"][name] = row
        print(name, json.dumps(row["kernel"]["enhanced_share"]), row["vs_v5"],
              {k2: round(v, 4) for k2, v in row["procrustes_vs_v5"].items()})
    (ROOT / "results/research/issue785/CANDIDATES.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
