"""Issue #865: offline kernel construction cost vs the zero-curvature path (no training)."""
from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "results/research/issue855"))
import verify_reference as V

MOTIFS = ["wedge", "m4", "m3", "recip", "ffl"]


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main():
    out = {"schema": "genrec.issue865.overhead/1", "motifs": {}}
    ids = np.load(REPO / "assets/behavior_graph_2018/item_ids.npy")
    for motif in MOTIFS:
        spec = V.MOTIFS[motif]
        tree = REPO / "stage2_RQ-VAE" / spec["tree"]
        sys.path.insert(0, str(tree))
        mod = __import__(spec["module"])
        cal = mod.load_calibration()
        # original graph for the zero-curvature path
        if motif == "wedge":
            import graphwedge as GM
            graph = GM.load_undirected(REPO.joinpath(*GM.GRAPH_REL)); base_mod = GM
        elif motif == "m4":
            import graphm4 as GM4
            graph = V.GC.load_adjacency(); base_mod = GM4
        elif motif == "m3":
            import graphm3 as GM3
            graph = V.GC.load_adjacency(); base_mod = GM3
        elif motif == "recip":
            import graphrecip as GR
            graph = GR.load_forward(REPO.joinpath(*GR.FORWARD_REL)); base_mod = GR
        else:
            import graphffl as GF
            graph = GF.load_forward(REPO.joinpath(*GF.FORWARD_REL)); base_mod = GF
        a = V.build_motif_adjacency(motif, spec)

        t0 = time.perf_counter()
        rows, cols, blocks = V.motif_blocks(a, cal)
        sigmas = tuple(float(np.quantile(blocks[:, k], 0.5)) for k in range(4))
        c = np.asarray(cal["curvatures"], dtype=np.float64)
        gain = float(cal["gain"])
        weights = V.kernel_value(blocks, sigmas, c, gain)
        import scipy.sparse as sp
        out_adj = sp.csr_matrix(a).astype(np.float64).copy()
        out_adj.data = np.asarray(out_adj.data, dtype=np.float64) * weights
        out_adj.setdiag(0.0); out_adj.eliminate_zeros()
        if spec["norm"] == "sym":
            out_adj = ((out_adj + out_adj.T) * 0.5).tocsr(); out_adj.eliminate_zeros()
        t_kernel = time.perf_counter() - t0
        peak_kernel = rss_mb()

        t0 = time.perf_counter()
        g = V.diffusion(out_adj, spec["norm"])
        raw = V.GC.truncated_svd(g, rank=32, seed=42).astype(np.float64)
        degree = np.asarray(out_adj.sum(axis=1)).ravel()
        valid = degree > 0
        V.GC.standardize(raw, valid)
        t_target = time.perf_counter() - t0
        peak_target = rss_mb()

        t0 = time.perf_counter()
        base_mod.build_arrays(graph, ids.astype(np.int64))
        t_euclid = time.perf_counter() - t0
        peak_euclid = rss_mb()

        total = t_kernel + t_target
        out["motifs"][motif] = {
            "tree": spec["tree"],
            "norm": spec["norm"],
            "edges": int(a.nnz),
            "valid": int(valid.sum()),
            "t_kernel_s": round(t_kernel, 3),
            "t_target_s": round(t_target, 3),
            "t_total_s": round(total, 3),
            "t_euclid_s": round(t_euclid, 3),
            "relative_increment": round((total - t_euclid) / max(t_euclid, 1e-9), 3),
            "peak_rss_mb_after_kernel": round(peak_kernel, 1),
            "peak_rss_mb_after_target": round(peak_target, 1),
            "peak_rss_mb_after_euclid": round(peak_euclid, 1),
        }
        print(json.dumps({motif: out["motifs"][motif]}, indent=2), flush=True)
    (OUT / "OVERHEAD_TABLE.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
