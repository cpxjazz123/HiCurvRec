"""Issue #918: white-box diagnosis of the v28 vs #579 target-coordinate gap."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "tools/research/stage2/contract.py").is_file())
V28 = ROOT / "stage2_RQ-VAE/_archive/TIGER_2018_graphwedge_geokernel_v28_rq"
B579 = ROOT / "stage2_RQ-VAE/_archive/TIGER_2018_graphwedge_riccisigned_v3_rq"
sys.path.insert(0, str(V28))
sys.path.insert(0, str(B579))

import graphwedge as GW  # noqa: E402
import graphcoord as GC  # noqa: E402
import geokernel_v28_wedge as V  # noqa: E402
import riccikernel as R  # noqa: E402


def procrustes(a, b):
    ac = a - a.mean(axis=0, keepdims=True)
    bc = b - b.mean(axis=0, keepdims=True)
    na, nb = np.linalg.norm(ac), np.linalg.norm(bc)
    u, s, vt = np.linalg.svd(bc.T @ ac, full_matrices=False)
    fitted = (s.sum() / nb ** 2) * bc @ (u @ vt)
    return {"residual_frobenius": float(np.linalg.norm(ac - fitted) / na),
            "sum_cosine": float(s.sum() / (na * nb))}


def load(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: np.asarray(z[k]) for k in z.files}


def main():
    v28 = load(ROOT / "results/research/issue900/graphwedge_geokernel_v28_coords.npz")
    b579 = load(ROOT / "results/research/issue579/graphwedge_riccisigned_v3_coords.npz")
    vv = np.asarray(v28["valid"], bool)
    bv = np.asarray(b579["valid"], bool)
    shared = vv & bv
    out = {
        "schema": "genrec.issue918.target_diff/1",
        "shared_valid": int(shared.sum()),
        "procrustes_coords": procrustes(np.asarray(b579["coords"], float)[shared],
                                        np.asarray(v28["coords"], float)[shared]),
        "procrustes_raw": procrustes(np.asarray(b579["raw"], float)[shared],
                                     np.asarray(v28["raw"], float)[shared]),
        "column_pearson": [float(np.corrcoef(np.asarray(v28["coords"], float)[shared, k],
                                             np.asarray(b579["coords"], float)[shared, k])[0, 1])
                           for k in range(np.asarray(v28["coords"]).shape[1])],
    }
    # Same pipeline, swapped kernel weights.
    graph = GW.load_undirected(ROOT.joinpath(*GW.GRAPH_REL))
    ids = np.asarray(np.load(ROOT.joinpath(*GC.ITEMS_REL)), dtype=np.int64)
    a = GW.motif_matrix(graph)[0]
    cal = V.load_calibration()
    rows, cols, blocks = V._edge_block_distances(a, cal)
    sig = tuple(float(np.quantile(blocks[:, k], 0.5)) for k in range(V.BLOCKS))
    w_v28 = V.kernel_value(blocks, sig, cal["curvatures"], cal["gain"])
    adj_v28, w_v28b = V.weighted_adjacency(a, blocks, sig, cal["curvatures"], cal["gain"])
    cal579 = R.load_calibration()
    adj_579 = R.kernel_adjacency(a, cal579["curvatures"], cal579["raw"],
                                 cal579["block_scales"], gain=cal579["gain"])
    w_579 = np.asarray(adj_579.data, dtype=np.float64)
    out["weights"] = {
        "v28_min_q50_max_mean": [float(w_v28.min()), float(np.quantile(w_v28, .5)),
                                 float(w_v28.max()), float(w_v28.mean())],
        "b579_min_q50_max_mean": [float(w_579.min()), float(np.quantile(w_579, .5)),
                                  float(w_579.max()), float(w_579.mean())],
        "pearson": float(np.corrcoef(w_v28, w_579)[0, 1]),
        "spearman": float(np.corrcoef(sparse.csr_matrix(a).toarray().sum(0), w_579)[0, 1]) if False else None,
        "mean_abs_diff": float(np.abs(w_v28 - w_579).mean()),
        "relative_l2": float(np.linalg.norm(w_v28 - w_579) / np.linalg.norm(w_v28)),
    }
    # Rebuild targets through the identical zero-diag/SVD pipeline.
    arr_v, _ = V.ZD.build_arrays(adj_v28, ids, seed=V.SEED, rank=V.RANK)
    arr_swap, _ = V.ZD.build_arrays(adj_579, ids, seed=V.SEED, rank=V.RANK)
    sv, sb = np.asarray(arr_swap["valid"], bool), np.asarray(b579["valid"], bool)
    s2 = sv & sb
    out["pipeline"] = {
        "v28_weights_reproduced_procrustes": procrustes(
            np.asarray(arr_v["coords"], float)[shared], np.asarray(v28["coords"], float)[shared]),
        "b579_weights_via_v28_pipeline_vs_b579_target": procrustes(
            np.asarray(arr_swap["coords"], float)[s2], np.asarray(b579["coords"], float)[s2]),
        "v28_weights_vs_b579_weights_same_pipeline": procrustes(
            np.asarray(arr_swap["coords"], float)[s2], np.asarray(arr_v["coords"], float)[s2]),
    }
    # Truncation-rank sensitivity of the coordinate comparison.
    out["rank_sensitivity"] = {}
    for rank in (16, 32, 64):
        av, _ = V.ZD.build_arrays(adj_v28, ids, seed=V.SEED, rank=rank)
        ab, _ = V.ZD.build_arrays(adj_579, ids, seed=V.SEED, rank=rank)
        m = np.asarray(av["valid"], bool) & np.asarray(ab["valid"], bool)
        out["rank_sensitivity"][str(rank)] = procrustes(
            np.asarray(ab["coords"], float)[m], np.asarray(av["coords"], float)[m])["residual_frobenius"]
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
