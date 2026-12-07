"""Issue #799 diagnosis: migrate the v13 unified kernel to graphrecip.

Compares the v13 field with the v9 tanh field on the same frozen issue729 calibration, records the
score, the regime weight (alpha = 1 at this mixed-sign calibration), the rank-32 spectra of both
targets and the Procrustes residual.  No training.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v13_rq"
V9 = ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v9_rq"


def procrustes(a, b):
    ac = a - a.mean(axis=0, keepdims=True)
    bc = b - b.mean(axis=0, keepdims=True)
    na, nb = np.linalg.norm(ac), np.linalg.norm(bc)
    u, s, vt = np.linalg.svd(bc.T @ ac)
    fitted = (s.sum() / nb ** 2) * bc @ (u @ vt)
    return {"scale": float(s.sum() / nb ** 2),
            "residual_frobenius": float(np.linalg.norm(ac - fitted) / na)}


def stats(k):
    k = np.asarray(k, dtype=np.float64)
    return {"min": float(k.min()), "q25": float(np.quantile(k, .25)),
            "q50": float(np.quantile(k, .5)), "q75": float(np.quantile(k, .75)),
            "max": float(k.max()), "mean": float(k.mean()), "std": float(k.std()),
            "enhanced_share": float((k > 1).mean()), "damped_share": float((k < 1).mean())}


def spectrum(g):
    from scipy.sparse.linalg import svds
    vals = svds(g.astype(np.float64), k=32, which="LM", v0=np.ones(g.shape[0]), tol=1e-10)[1]
    vals = np.sort(vals)[::-1]
    return {"top10": [float(x) for x in vals[:10]],
            "effective_rank": float(vals.sum() ** 2 / (vals ** 2).sum())}


def build(GC, GR, ZD, graph, ids, weights):
    a = GR.reciprocal_adjacency(graph)
    out = a.copy(); out.data = np.asarray(out.data, dtype=np.float64) * weights
    out.setdiag(0.0); out.eliminate_zeros()
    out = ((out + out.T) * 0.5).tocsr(); out.eliminate_zeros()
    arrays, diag = ZD.build_arrays(out, ids, seed=42, rank=32)
    return arrays, out


def main() -> None:
    out = {"schema": "genrec.issue799.diagnosis/1", "arms": {}}

    sys.path.insert(0, str(TREE))
    import geokernel_v13_recip as K13  # noqa: E402
    import graphrecip as GR  # noqa: E402
    import graphcoord as GC  # noqa: E402
    import zero_diag as ZD  # noqa: E402
    cal = K13.load_calibration()
    forward = GR.load_forward(ROOT.joinpath(*GR.FORWARD_REL))
    ids = np.asarray(np.load(ROOT.joinpath(*GC.ITEMS_REL)), dtype=np.int64)
    a = GR.reciprocal_adjacency(forward)
    _, _, blocks = K13._edge_block_distances(a, cal)
    sigmas = np.array([np.quantile(blocks[:, k], 0.5) for k in range(blocks.shape[1])])
    k13 = K13.kernel_value(blocks, sigmas, cal["curvatures"], cal["gain"])
    z = K13.score(blocks, sigmas, cal["curvatures"])
    arr13, adj13 = build(GC, GR, ZD, forward, ids, k13)
    from zero_diag import zero_diag_diffusion_matrix
    _, g13, _ = zero_diag_diffusion_matrix(adj13)
    out["arms"]["graphrecip"] = {
        "alpha": K13.asymmetry(cal["curvatures"]),
        "gain": cal["gain"],
        "curvatures": cal["curvatures"].tolist(),
        "curvature_reference_norm": K13.CURVATURE_REFERENCE_NORM,
        "robust_scale": K13.robust_scale(z),
        "balanced_cap": K13.balanced_cap(cal["gain"]),
        "score_z": {"min": float(z.min()), "q25": float(np.quantile(z, .25)),
                    "q50": float(np.quantile(z, .5)), "q75": float(np.quantile(z, .75)),
                    "max": float(z.max()), "std": float(z.std())},
        "kernel_v13": stats(k13),
        "spectrum_v13": spectrum(g13),
        "calibration_sha256": cal["sha256"],
        "calibration_content_digest": cal["content_digest"],
        "motif_edges": int(a.nnz),
    }
    del sys.modules["geokernel_v13_recip"], sys.modules["graphrecip"], sys.modules["graphcoord"], sys.modules["zero_diag"]
    sys.path.pop(0)

    sys.path.insert(0, str(V9))
    import geokernel_v9_recip as K9  # noqa: E402
    k9 = K9.kernel_value(blocks, sigmas, cal["curvatures"], cal["gain"])
    out["arms"]["graphrecip"]["kernel_v9"] = stats(k9)
    out["arms"]["graphrecip"]["field_max_abs"] = float(np.max(np.abs(k13 - k9)))
    del sys.modules["geokernel_v9_recip"]
    sys.path.pop(0)

    v9_target = np.load(ROOT / "results/research/issue770/graphrecip_geokernel_v9_coords.npz")
    v9v = np.asarray(v9_target["valid"], dtype=bool) & np.asarray(arr13["valid"], dtype=bool)
    out["arms"]["graphrecip"]["procrustes_v13_vs_v9"] = procrustes(
        np.asarray(v9_target["coords"], float)[v9v], np.asarray(arr13["coords"], float)[v9v])
    out["arms"]["graphrecip"]["shared_valid"] = int(v9v.sum())

    (ROOT / "results/research/issue799/DIAGNOSIS.json").write_text(json.dumps(out, indent=2) + "\n")
    row = out["arms"]["graphrecip"]
    print("alpha=%.6f gain=%.6f cap=%.6f robust=%.6f" % (
        row["alpha"], row["gain"], row["balanced_cap"], row["robust_scale"]))
    for key in ("kernel_v9", "kernel_v13"):
        s = row[key]
        print("%s min/q25/q50/q75/max/mean/std %.4f/%.4f/%.4f/%.4f/%.4f/%.4f/%.4f" % (
            key, s["min"], s["q25"], s["q50"], s["q75"], s["max"], s["mean"], s["std"]))
    print("field max abs diff", row["field_max_abs"])
    print("procrustes", row["procrustes_v13_vs_v9"])


if __name__ == "__main__":
    main()
