"""Issue #971: damped-kernel target diagnosis (rank, spectrum, root cause)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(".").resolve()
sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v39_rq"))
import geokernel_v39_ffl as K  # noqa: E402
import graphcoord as GC  # noqa: E402
import graphffl as GF  # noqa: E402

OUT = ROOT / "results/research/issue971"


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


def directed_unweighted_target(calibration, item_ids):
    """Diagnostic: the same pipeline on the unweighted directed FFL operator (no kernel)."""
    graph = GF.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz")
    _, w = GF.ffl_adjacency(graph)
    degree = np.asarray(w.sum(axis=1)).ravel()
    valid = degree > 0
    inv = np.zeros_like(degree)
    inv[valid] = 1.0 / np.sqrt(degree[valid])
    s = (sparse.diags(inv) @ w).tocsr()
    g = (s + 0.5 * (s @ s)).tocsr()
    g.setdiag(0.0)
    g.eliminate_zeros()
    raw = GC.truncated_svd(g, rank=32, seed=42).astype(np.float64)
    return raw, valid


def main() -> int:
    identity = json.loads((OUT / "graphffl_geokernel_v39_identity.json").read_text())
    v39 = load(OUT / "graphffl_geokernel_v39_coords.npz")
    v37 = load(ROOT / "results/research/issue962/graphffl_geokernel_v37_coords.npz")
    frozen = load(ROOT / "results/research/issue498/motif_ffl_coords.npz")
    calibration = K.load_calibration()
    ids = np.asarray(calibration["item_ids"], dtype=np.int64)
    unweighted_raw, unweighted_valid = directed_unweighted_target(calibration, ids)
    mask = v39["valid"].astype(bool)
    result = {
        "schema": "genrec.issue971.diagnosis/1",
        "target": {"sha256": identity["target_sha256"], "digest": identity["target_digest"],
                   "valid": int(identity["valid"]), "motif_edges": int(identity["motif_edges"]),
                   "asymmetric_edges": int(identity["asymmetric_edges"]),
                   "beta": identity["beta"], "gain": identity["gain"]},
        "kernel": {k: identity[k] for k in
                   ("kernel_min", "kernel_q25", "kernel_q50", "kernel_q75", "kernel_max",
                    "kernel_mean", "enhanced_share", "damped_share",
                    "kernel_undamped_min", "kernel_undamped_q50", "kernel_undamped_max",
                    "kernel_undamped_mean")},
        "spectra": {"v39": spectrum(v39["raw"]), "v37": spectrum(v37["raw"]),
                    "frozen_498": spectrum(frozen["raw"]),
                    "directed_unweighted": spectrum(unweighted_raw)},
        "comparisons": {
            "v39_vs_v37": {"shared_valid": int(mask.sum()),
                           "procrustes_residual": procrustes(v39["coords"][mask].astype(np.float64),
                                                             v37["coords"][mask].astype(np.float64))},
            "v37_vs_frozen": {"shared_valid": int(mask.sum()),
                              "procrustes_residual": procrustes(v37["coords"][mask].astype(np.float64),
                                                                frozen["coords"][mask].astype(np.float64))},
        },
        "hypothesis": {"requirement": "effective rank > 4.240253346302413",
                       "observed": spectrum(v39["raw"])["effective_rank"],
                       "met": spectrum(v39["raw"])["effective_rank"] > 4.240253346302413,
                       "action": "record and stop; no second-stage run"},
        "note_asym": "expected 135104 from v37; damping collapses 74 near-equal weight pairs into exact float equality in (out-out.T).nnz while motif_edges stays 71310",
        "training_started": False,
    }
    (OUT / "DIAGNOSIS.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["spectra"], indent=1))
    print(json.dumps(result["hypothesis"], indent=1))
    print(json.dumps(result["comparisons"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
