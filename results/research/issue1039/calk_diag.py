"""Issue #1039: CALK weight diagnostics for the five motifs (no target change)."""
from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TREE = ROOT / "stage2_RQ-VAE" / "TIGER_2018_graphm3_geokernel_u2_calk_rq"
sys.path.insert(0, str(TREE))
import calk  # noqa: E402

CAL = {
    "m3": "results/research/issue572/motif_tri_curvdiff2_coords.npz",
    "ffl": "results/research/issue600/motif_ffl_curvdiff_coords.npz",
    "wedge": "results/research/issue572/motif_wedge_curvdiff_coords.npz",
    "m4": "results/research/issue553/motif_m4_curvdiff_coords.npz",
    "recip": "results/research/issue729/motif_recip_mixed_coords.npz",
}

out = {"schema": "genrec.issue1039.calk_diag/1", "rule_id": calk.RULE_ID,
       "constants": {"C0": calk.C0, "gamma": calk.GAMMA, "Z": calk.Z_CLIP,
                     "W_MIN": calk.W_MIN, "W_MAX": calk.W_MAX},
       "motifs": {}}
for motif, rel in CAL.items():
    path = ROOT / rel
    with np.load(path, allow_pickle=False) as z:
        cal = {key: z[key] for key in ("raw", "curvatures", "block_scales", "valid")}
    w, degenerate = calk.weights(cal)
    valid = np.asarray(cal["valid"], dtype=bool)
    wv = w[valid]
    out["motifs"][motif] = {
        "calibration": str(path),
        "calibration_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "curvatures": [float(v) for v in cal["curvatures"]],
        "kappa": calk.kappa(cal["curvatures"]),
        "degenerate": bool(degenerate),
        "valid": int(valid.sum()),
        "w_min": float(wv.min()), "w_p50": float(np.median(wv)), "w_max": float(wv.max()),
        "w_mean": float(wv.mean()), "w_unique": int(len(np.unique(wv))),
        "effective_sample_size": float(wv.sum() ** 2 / (wv ** 2).sum()),
        "enhanced_share": float((wv > 1.0).mean()),
        "damped_share": float((wv < 1.0).mean()),
        "finite": bool(np.isfinite(wv).all()),
    }
target = ROOT / "results/research/issue1039/calk_diag.json"
target.write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps({m: {k: out["motifs"][m][k] for k in ("kappa", "w_min", "w_p50", "w_max", "w_unique", "enhanced_share", "damped_share")}
                  for m in out["motifs"]}, indent=1))
print(target)
