"""Issue #972: v40 symmetrised target diagnosis (rank, spectrum, comparisons)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(".").resolve()
sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v40_rq"))
import geokernel_v40_ffl as K  # noqa: E402
import graphffl as GF  # noqa: E402

OUT = ROOT / "results/research/issue972"


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: np.asarray(data[k]) for k in ("raw", "coords", "valid")}


def spectrum(raw):
    values = np.linalg.svd(raw.astype(np.float64), compute_uv=False)
    values = values[values > 0]
    return {"top5": [float(v) for v in values[:5]],
            "effective_rank": float(values.sum() ** 2 / (values ** 2).sum())}


def procrustes(left, right):
    u, _, vt = np.linalg.svd(right.T @ left)
    return float(np.linalg.norm(right @ (u @ vt) - left) / np.linalg.norm(left))


def main() -> int:
    identity = json.loads((OUT / "graphffl_geokernel_v40_identity.json").read_text())
    v40 = load(OUT / "graphffl_geokernel_v40_coords.npz")
    frozen = load(ROOT / "results/research/issue498/motif_ffl_coords.npz")
    v37 = load(ROOT / "results/research/issue962/graphffl_geokernel_v37_coords.npz")
    graph = GF.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz")
    a, _ = GF.ffl_adjacency(graph)
    mask40 = v40["valid"].astype(bool)
    mask_frozen = frozen["valid"].astype(bool)
    shared = mask40 & mask_frozen
    result = {
        "schema": "genrec.issue972.diagnosis/1",
        "target": {"sha256": identity["target_sha256"], "digest": identity["target_digest"],
                   "valid": int(identity["valid"]), "motif_edges": int(identity["motif_edges"]),
                   "asymmetric_edges": int(identity["asymmetric_edges"]),
                   "gain": identity["gain"], "directed": identity["directed"]},
        "kernel": {k: identity[k] for k in
                   ("kernel_min", "kernel_q25", "kernel_q50", "kernel_q75", "kernel_max",
                    "kernel_mean", "enhanced_share", "damped_share")},
        "spectra": {"v40": spectrum(v40["raw"]), "frozen_498": spectrum(frozen["raw"]),
                    "v37": spectrum(v37["raw"])},
        "comparisons": {
            "v40_vs_frozen": {"shared_valid": int(shared.sum()),
                              "procrustes_residual": procrustes(
                                  v40["coords"][shared].astype(np.float64),
                                  frozen["coords"][shared].astype(np.float64))},
            "v40_vs_v37": {"shared_valid": int(mask40.sum() & mask40.sum()),
                           "procrustes_residual": procrustes(
                               v40["coords"][mask40].astype(np.float64),
                               v37["coords"][mask40].astype(np.float64))},
        },
        "frozen_motif_adjacency_nnz": int(a.nnz),
        "hypothesis": {"requirement": "effective rank > 10",
                       "observed": spectrum(v40["raw"])["effective_rank"],
                       "met": spectrum(v40["raw"])["effective_rank"] > 10.0,
                       "closer_to_frozen": abs(spectrum(v40["raw"])["effective_rank"] - 31.10076625099704)
                                           < abs(spectrum(v37["raw"])["effective_rank"] - 31.10076625099704)},
        "training_started": False,
    }
    (OUT / "DIAGNOSIS.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["spectra"], indent=1))
    print(json.dumps(result["comparisons"], indent=1))
    print(json.dumps(result["hypothesis"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
