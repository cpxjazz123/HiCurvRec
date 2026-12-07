"""Issue #830 baseline probe: graphwedge v20/v11 vs the #579 ricci-signed target.

Builds the v20(wedge) target (w=0 on wedge, i.e. the v18 formula) and compares it with
the frozen v11 (#785) and #579 targets: kernel stats, RANK=32 raw-coordinate spectra,
effective rank, and Procrustes residuals.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[3]
AREF = 0.14184212840073654
WEDGE_GAIN = 0.40509366091111926
AFFINE_INTERCEPT = -0.2781295756934051
AFFINE_SLOPE = 0.26995379986688933
ENVELOPE_LO = -4.513937995365573
ENVELOPE_HI = 0.505098691380538
ABS_WEIGHT, NORM_WEIGHT, LOCAL_WEIGHT = 2.0, 0.5, 0.2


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


def spectrum(raw):
    s = np.linalg.svd(np.asarray(raw, float), compute_uv=False)
    s = np.sort(s)[::-1][:32]
    return {"top10": [float(x) for x in s[:10]],
            "effective_rank": float(s.sum() ** 2 / (s ** 2).sum())}


def main():
    sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v11_rq"))
    import geokernel_v11_wedge as KW  # noqa: E402
    import graphwedge as GW  # noqa: E402
    import graphcoord as GC  # noqa: E402
    import zero_diag as ZD  # noqa: E402
    cal = KW.load_calibration()
    graph = GW.load_undirected(ROOT.joinpath(*GW.GRAPH_REL))
    a = GW.motif_matrix(graph)[0]
    ids = np.asarray(np.load(ROOT.joinpath(*GC.ITEMS_REL)), dtype=np.int64)
    _, _, blocks = KW._edge_block_distances(a, cal)
    sig = np.array([np.quantile(blocks[:, k], .5) for k in range(blocks.shape[1])])
    c = np.asarray(cal["curvatures"], float)
    gain = float(cal["gain"])
    # v20(wedge): a=0.251 < 0.265 -> w=0; alpha=1 (rho=1) -> the affine envelope.
    r = (blocks / sig.reshape(1, -1)) ** 2
    d = np.sqrt((blocks * blocks).sum(axis=1) + 1e-12)
    scale = float(np.quantile(d, .25))  # alpha=1 -> q25 branch
    s_abs = 1.0 - (d / (scale + 1e-12)) ** 2
    s_global = 1.0 - r.mean(axis=1)
    wb = c / (np.abs(c).sum() + 1e-30)
    s_local_signed = (wb.reshape(1, -1) * (1 - r)).sum(axis=1)
    z = (ABS_WEIGHT * s_abs + NORM_WEIGHT * s_global + LOCAL_WEIGHT * s_local_signed)
    m = np.clip(AFFINE_INTERCEPT + AFFINE_SLOPE * z, ENVELOPE_LO, ENVELOPE_HI)
    k20 = np.exp(np.clip(KW.curvature_gain(c, gain) * m, -50, 50))
    out_signed = sparse.csr_matrix(a).astype(np.float64).copy()
    out_signed.data = np.asarray(out_signed.data, np.float64) * k20
    out_signed.setdiag(0.0)
    out_signed.eliminate_zeros()
    out_signed = ((out_signed + out_signed.T) * 0.5).tocsr()
    out_signed.eliminate_zeros()
    arr, _ = ZD.build_arrays(out_signed, ids, seed=42, rank=32)

    t11 = np.load(ROOT / "results/research/issue785/graphwedge_geokernel_v11_coords.npz")
    t579 = np.load(ROOT / "results/research/issue579/graphwedge_riccisigned_v3_coords.npz")
    v = np.asarray(t11["valid"], bool) & np.asarray(t579["valid"], bool) & np.asarray(arr["valid"], bool)
    report = {
        "schema": "genrec.issue830.wedge_probe/1",
        "calibration_sha256": cal["sha256"],
        "curvatures": c.tolist(), "gain": gain,
        "kernel_v20_wedge": stats(k20),
        "kernel_v11_identity": json.loads((ROOT / "results/research/issue786/graphwedge_geokernel_v11_identity.json").read_text())
        if (ROOT / "results/research/issue786/graphwedge_geokernel_v11_identity.json").is_file() else None,
        "kernel_579_identity": json.loads((ROOT / "results/research/issue579/graphwedge_target_identity.json").read_text()),
        "spectrum_v20": spectrum(arr["raw"]),
        "spectrum_v11": spectrum(t11["raw"]),
        "spectrum_579": spectrum(t579["raw"]),
        "procrustes_v20_vs_v11": procrustes(np.asarray(t11["coords"], float)[v],
                                            np.asarray(arr["coords"], float)[v]),
        "procrustes_v20_vs_579": procrustes(np.asarray(t579["coords"], float)[v],
                                            np.asarray(arr["coords"], float)[v]),
        "procrustes_v11_vs_579": procrustes(np.asarray(t579["coords"], float)[v],
                                            np.asarray(t11["coords"], float)[v]),
        "shared_valid": int(v.sum()),
    }
    (ROOT / "results/research/issue830/WEDGE_PROBE.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in (
        "kernel_v20_wedge", "spectrum_v20", "spectrum_v11", "spectrum_579",
        "procrustes_v20_vs_v11", "procrustes_v20_vs_579", "procrustes_v11_vs_579",
        "shared_valid")}, indent=1))


if __name__ == "__main__":
    main()
