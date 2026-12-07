"""Issue #834 diagnosis: v11 vs v21 on graphwedge — where the 0.04347 Procrustes costs 103 hits.

Quantifies (a) the local-block sign difference on every edge, (b) the negative-curvature
block's role, (c) the diffusion spectrum/subspace rotation, (d) target 10-NN churn,
(e) the SID L1/L2/L3 churn, and (f) the Stage3 first-loss transitions.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse

ROOT = Path(__file__).resolve().parents[3]
TREE11 = ROOT / "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v11_rq"
TREE21 = ROOT / "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v21_rq"
sys.path.insert(0, str(TREE21))
import graphcoord as GC  # noqa: E402
import graphwedge as GW  # noqa: E402
import geokernel_v21_wedge as K  # noqa: E402

OUT = Path(__file__).resolve().parent


def spearman(a, b):
    ar = np.argsort(np.argsort(a)).astype(np.float64)
    br = np.argsort(np.argsort(b)).astype(np.float64)
    ar -= ar.mean(); br -= br.mean()
    return float((ar * br).sum() / np.sqrt((ar * ar).sum() * (br * br).sum()))


def main():
    cal = K.load_calibration()
    graph = GW.load_undirected(ROOT.joinpath(*GW.GRAPH_REL))
    a = GW.motif_matrix(graph)[0]
    _, _, blocks = K._edge_block_distances(a, cal)
    sig = tuple(float(np.quantile(blocks[:, k], .5)) for k in range(blocks.shape[1]))
    c = np.asarray(cal["curvatures"], float)
    gain = float(cal["gain"])
    alpha = K.asymmetry(c)
    r = (blocks / np.asarray(sig).reshape(1, -1)) ** 2
    w_signed = c / np.abs(c).sum()
    w_unsigned = np.abs(c) / np.abs(c).sum()
    s_local_21 = (w_signed.reshape(1, -1) * (1 - r)).sum(axis=1)
    s_local_11 = (w_unsigned.reshape(1, -1) * (1 - r)).sum(axis=1)
    # v11 score term: 2 s_abs + 0.5 s_global + 0.2 s_local_unsigned (alpha=1 -> q25 scale).
    d = np.sqrt((blocks * blocks).sum(axis=1) + 1e-12)
    q25 = float(np.quantile(d, .25))
    s_abs = 1 - (d / (q25 + 1e-12)) ** 2
    s_global = 1 - r.mean(axis=1)
    z11 = 2.0 * s_abs + 0.5 * s_global + 0.2 * s_local_11
    z21 = 2.0 * s_abs + 0.5 * s_global + 0.2 * s_local_21
    m = np.clip(K.AFFINE_INTERCEPT + K.AFFINE_SLOPE * z11, K.ENVELOPE_LO, K.ENVELOPE_HI)
    m21 = np.clip(K.AFFINE_INTERCEPT + K.AFFINE_SLOPE * z21, K.ENVELOPE_LO, K.ENVELOPE_HI)
    g_eff = K.curvature_gain(c, gain)
    k11 = np.exp(np.clip(g_eff * m, -50, 50))
    k21 = np.exp(np.clip(g_eff * m21, -50, 50))

    # Negative-curvature block (index of the negative curvature) contribution.
    neg_k = int(np.argmin(c))
    neg_term_11 = w_unsigned[neg_k] * (1 - r[:, neg_k])
    neg_term_21 = w_signed[neg_k] * (1 - r[:, neg_k])
    delta_local = s_local_21 - s_local_11

    top = np.argsort(k11)[::-1][:2000]
    report = {
        "schema": "genrec.issue834.diagnosis/1",
        "calibration_sha256": cal["sha256"], "curvatures": c.tolist(), "gain": gain,
        "alpha": alpha,
        "edges": int(len(k11)),
        "kernel_v11": {"min": float(k11.min()), "max": float(k11.max()),
                       "mean": float(k11.mean()), "enhanced_share": float((k11 > 1).mean())},
        "kernel_v21": {"min": float(k21.min()), "max": float(k21.max()),
                       "mean": float(k21.mean()), "enhanced_share": float((k21 > 1).mean())},
        "kernel_delta": {"mean_abs": float(np.abs(k21 - k11).mean()),
                         "max_abs": float(np.abs(k21 - k11).max())},
        "spearman_kernel": spearman(k11, k21),
        "spearman_local": spearman(s_local_11, s_local_21),
        "top2000_overlap": int(len(set(top) & set(np.argsort(k21)[::-1][:2000]))),
        "negative_block": {"index": neg_k, "curvature": float(c[neg_k]),
                           "weight_unsigned": float(w_unsigned[neg_k]),
                           "weight_signed": float(w_signed[neg_k])},
        "delta_local": {"mean": float(delta_local.mean()), "std": float(delta_local.std()),
                        "corr_with_neg_term": float(np.corrcoef(delta_local, neg_term_21)[0, 1]),
                        "share_positive": float((delta_local > 0).mean())},
        "sign_flip_share": float(((k11 - 1) * (k21 - 1) < 0).mean()),
    }
    # diffusion subspace rotation
    def diffmat(k):
        out = sparse.csr_matrix(a).astype(np.float64).copy()
        out.data = np.asarray(out.data, np.float64) * k
        out.setdiag(0.0); out.eliminate_zeros()
        out = ((out + out.T) * 0.5).tocsr(); out.eliminate_zeros()
        s, g, _ = GC.diffusion_matrix(out)
        return g
    g11, g21 = diffmat(k11), diffmat(k21)
    from scipy.sparse.linalg import svds
    n = g11.shape[0]
    rng = np.random.default_rng(42)
    v0 = rng.standard_normal(n)
    u11, s11, _ = svds(g11.astype(np.float64), k=16, which="LM", v0=v0, tol=1e-10, maxiter=10000)
    u21, s21, _ = svds(g21.astype(np.float64), k=16, which="LM", v0=v0, tol=1e-10, maxiter=10000)
    o11, o21 = np.argsort(s11)[::-1], np.argsort(s21)[::-1]
    u11, s11 = u11[:, o11], s11[o11]
    u21, s21 = u21[:, o21], s21[o21]
    cos = np.linalg.svd(u11.T @ u21, compute_uv=False)
    report["diffusion"] = {"top16_singular_cos_min": float(cos.min()),
                           "top16_singular_cos_mean": float(cos.mean()),
                           "s11_top6": [float(x) for x in s11[:6]],
                           "s21_top6": [float(x) for x in s21[:6]]}
    # target 10-NN churn
    t11 = np.load(ROOT / "results/research/issue785/graphwedge_geokernel_v11_coords.npz")
    t21 = np.load(ROOT / "results/research/issue830/graphwedge_geokernel_v21_coords.npz")
    co11 = np.asarray(t11["coords"], float); co21 = np.asarray(t21["coords"], float)
    valid = np.asarray(t11["valid"], bool) & np.asarray(t21["valid"], bool)
    vv = np.where(valid)[0]
    X11, X21 = co11[vv], co21[vv]
    if len(vv) > 3000:
        sub = np.random.default_rng(0).choice(len(vv), 3000, replace=False)
        X11, X21 = X11[sub], X21[sub]
    d11 = ((X11[:, None, :] - X11[None, :, :]) ** 2).sum(-1)
    d21 = ((X21[:, None, :] - X21[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d11, np.inf); np.fill_diagonal(d21, np.inf)
    nn11 = np.argsort(d11, axis=1)[:, :10]; nn21 = np.argsort(d21, axis=1)[:, :10]
    jac = np.array([len(set(r1) & set(r2)) / 10.0 for r1, r2 in zip(nn11, nn21)])
    report["target_nn10"] = {"sampled_items": int(len(X11)), "mean_jaccard": float(jac.mean()),
                             "share_below_0.5": float((jac < .5).mean())}
    # SID churn
    s11p = ROOT / "results/stage2_RQ-VAE/_runs/stage2_95c70f95854047d499edf251395c0ad7/TIGER_2018_graphwedge_geokernel_v11_rq/result/item_sids.json"
    s21p = ROOT / "results/stage2_RQ-VAE/_runs/stage2_aae8c32cff0a42d181fca7d08f3d82cd/TIGER_2018_graphwedge_geokernel_v21_rq/result/item_sids.json"
    s11 = np.asarray([json.loads(s11p.read_text())[str(i)] for i in range(9922)], dtype=np.int64)
    s21 = np.asarray([json.loads(s21p.read_text())[str(i)] for i in range(9922)], dtype=np.int64)
    report["sid_churn"] = {
        "l1_same": float((s11[:, 0] == s21[:, 0]).mean()),
        "l2_same": float((s11[:, 1] == s21[:, 1]).mean()),
        "l3_same": float((s11[:, 2] == s21[:, 2]).mean()),
        "full_same": float((s11 == s21).all(axis=1).mean()),
        "l1_distinct_v11": int(len(np.unique(s11[:, 0]))),
        "l1_distinct_v21": int(len(np.unique(s21[:, 0]))),
    }
    # Stage3 first-loss transitions
    def trace(p):
        with np.load(p, allow_pickle=True) as z:
            return {k: np.asarray(z[k]) for k in ("hit", "L1_survived", "L2_survived", "L3_survived")}
    tr11 = trace(ROOT / "results/stage3_T5Train/TIGER_2018_graphwedge_geokernel_v11_rq/logs/Amazon_2018_Instruments/Dec-07-2026_11-22-41/decode_trace.npz")
    tr21 = trace(ROOT / "results/stage3_T5Train/TIGER_2018_graphwedge_geokernel_v21_rq/logs/Amazon_2018_Instruments/Dec-07-2026_23-23-12/decode_trace.npz")
    h11 = tr11["hit"].astype(bool); h21 = tr21["hit"].astype(bool)
    l1m = ~tr11["L1_survived"].astype(bool); l1n = ~tr21["L1_survived"].astype(bool)
    report["stage3"] = {
        "hits_v11": int(h11.sum()), "hits_v21": int(h21.sum()),
        "lost_hits": int((h11 & ~h21).sum()), "gained_hits": int((~h11 & h21).sum()),
        "v11_hit_v21_L1_loss": int((h11 & l1n).sum()),
        "v21_hit_v11_L1_loss": int((h21 & l1m).sum()),
        "l1_firstloss_v11": int(l1m.sum()), "l1_firstloss_v21": int(l1n.sum()),
    }
    (OUT / "DIAGNOSIS.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
