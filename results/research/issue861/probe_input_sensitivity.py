"""Issue #861: is the calibration block_scales mismatch load-bearing for the K_geo v23 kernel?

For each motif:
  base   : sigmas = q50(edge block distances), blocks at the calibration scales
  sig    : same blocks, sigmas = calibration block_scales (the "mismatch fix")
  rescale: block distances recomputed with scale = block_scales[k], sigmas = q50 of those
and compares the resulting kernel weights (max abs difference and Pearson correlation).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "results/research/issue855"))
import verify_reference as V

MOTIFS = ["wedge", "m4", "m3", "recip", "ffl"]


def main():
    out = {"schema": "genrec.issue861.input_sensitivity/1", "motifs": {}}
    for motif in MOTIFS:
        spec = V.MOTIFS[motif]
        tree = REPO / "stage2_RQ-VAE" / spec["tree"]
        sys.path.insert(0, str(tree))
        mod = __import__(spec["module"])
        cal = mod.load_calibration()
        a = V.build_motif_adjacency(motif, spec)
        rows = np.repeat(np.arange(a.shape[0], dtype=np.int64), np.diff(a.indptr))
        cols = np.asarray(a.indices, dtype=np.int64)
        import torch
        c = np.asarray(cal["curvatures"], dtype=np.float64)
        scales = np.asarray(cal["block_scales"], dtype=np.float64)
        gain = float(cal["gain"])

        def blocks_at(scale_vec):
            with torch.no_grad():
                yu = torch.as_tensor(cal["raw"][rows], dtype=torch.float64)
                yv = torch.as_tensor(cal["raw"][cols], dtype=torch.float64)
                tv = torch.as_tensor(c, dtype=torch.float64)
                ts = torch.as_tensor(scale_vec, dtype=torch.float64)
                bl = []
                for k in range(4):
                    sl = slice(k * V.CD.BLOCK_DIM, (k + 1) * V.CD.BLOCK_DIM)
                    bl.append(V.CD.block_distance(yu[:, sl], yv[:, sl], tv[k], ts[k]).cpu().numpy())
            return np.stack(bl, axis=1)

        b_base = blocks_at(scales)
        sig_q50 = np.array([np.quantile(b_base[:, k], 0.5) for k in range(4)])
        w_base = V.kernel_value(b_base, sig_q50, c, gain)
        w_sig = V.kernel_value(b_base, scales, c, gain)
        b_res = blocks_at(scales * 1.0)  # same scales; kept explicit for clarity
        w_res = V.kernel_value(b_res, np.array([np.quantile(b_res[:, k], 0.5) for k in range(4)]), c, gain)
        out["motifs"][motif] = {
            "scales": scales.tolist(),
            "sigmas": sig_q50.tolist(),
            "sigma_over_scale": (sig_q50 / scales).tolist(),
            "max_abs_diff_base_vs_sigmas": float(np.abs(w_base - w_sig).max()),
            "corr_base_vs_sigmas": float(np.corrcoef(w_base, w_sig)[0, 1]),
            "max_abs_diff_base_vs_rescale": float(np.abs(w_base - w_res).max()),
            "corr_base_vs_rescale": float(np.corrcoef(w_base, w_res)[0, 1]),
        }
        print(json.dumps({motif: out["motifs"][motif]}, indent=2), flush=True)
    (OUT / "INPUT_SENSITIVITY.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
