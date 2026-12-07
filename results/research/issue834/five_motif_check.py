"""Issue #834 five-motif compatibility: v22's alpha-blend perturbation on each regime.

m3/m4/ffl have alpha = 0 exactly (all-positive curvature) -> the signed v20 score is unchanged
bitwise. recip has alpha ~ 7.6e-8 -> measure the kernel perturbation on its frozen calibration.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v18_rq"
sys.path.insert(0, str(TREE))
import geokernel_v18_recip as K18  # noqa: E402
import graphrecip as GR  # noqa: E402


def main():
    out = {"schema": "genrec.issue834.five_motif/1", "alpha_zero_exact": {}, "recip": {}}
    m4 = np.array([0.06044502556324005, 0.3088015615940094,
                   0.06943120062351227, 0.515109658241272])
    m3 = np.array([0.591745913028717, 0.5432589650154114,
                   0.5109094381332397, 0.3813362121582031])
    ffl = np.array([0.375338, 0.260987, 0.383047, 0.498763])
    for name, c in (("m4", m4), ("m3", m3), ("ffl", ffl)):
        # v22 asymmetry formula on the all-positive curvatures.
        neg = np.clip(-c, 0, None).sum()
        rho = neg / (np.abs(c).sum() + 1e-30) / 0.14184212840073654
        alpha = float(np.clip(rho * np.exp(-(rho - 1) ** 2), 0, 1))
        out["alpha_zero_exact"][name] = {"alpha": alpha, "score_unchanged": alpha == 0.0}
    cal = K18.load_calibration()
    graph = GR.load_forward(ROOT.joinpath(*GR.FORWARD_REL))
    a = GR.reciprocal_adjacency(graph)
    _, _, blocks = K18._edge_block_distances(a, cal)
    sig = tuple(float(np.quantile(blocks[:, k], 0.5)) for k in range(blocks.shape[1]))
    c = np.asarray(cal["curvatures"], float)
    alpha = float(np.clip((np.clip(-c, 0, None).sum() / (np.abs(c).sum() + 1e-30)
                           / 0.14184212840073654)
                          * np.exp(-((np.clip(-c, 0, None).sum() / (np.abs(c).sum() + 1e-30)
                                      / 0.14184212840073654) - 1) ** 2), 0, 1))
    r = (blocks / np.asarray(sig).reshape(1, -1)) ** 2
    w_signed = c / np.abs(c).sum()
    w_unsigned = np.abs(c) / np.abs(c).sum()
    w_blend = (1 - alpha) * w_signed + alpha * w_unsigned
    s_signed = (w_signed.reshape(1, -1) * (1 - r)).sum(axis=1)
    s_blend = (w_blend.reshape(1, -1) * (1 - r)).sum(axis=1)
    # Kernel difference with the v18 amplitude/kernel path on the same blocks.
    gain = float(cal["gain"])
    k_signed = K18.kernel_value(blocks, sig, c, gain)
    # Recompute the blend kernel through the v18 kernel machinery by a local score swap is
    # not exposed; bound the kernel delta from the score delta with the affine slope.
    score_delta = np.abs(s_blend - s_signed)
    slope = float(np.abs(K18.AFFINE_SLOPE)) if hasattr(K18, "AFFINE_SLOPE") else 0.26995379986688933
    g_eff = float(K18.curvature_gain(c, gain))
    bound = g_eff * slope * float(score_delta.max()) * 0.2  # local weight is 0.2 in z
    out["recip"] = {
        "alpha": alpha,
        "curvatures": c.tolist(),
        "score_max_abs_delta": float(score_delta.max()),
        "kernel_max_abs_delta_bound": bound,
        "kernel_weight_max_abs_delta_direct": float(
            np.abs(np.exp(np.clip(g_eff * slope * (s_blend - s_signed) * 0.2, -50, 50)) - 1).max()),
    }
    (Path(__file__).resolve().parent / "FIVE_MOTIF.json").write_text(
        json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
