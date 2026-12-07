"""Issue #849 (offline, no training): export the frozen K_geo v23 weighted adjacency
of one motif so the diffusion/spectral variants can be recomputed without retraining.

Run inside the corresponding Stage2 tree (the tree's modules are imported first):

    genrec_env_v2/bin/python3.9 results/research/issue849/export_motif.py wedge

Writes results/research/issue849/adj_<motif>.npz with the stored CSR entries of the
weighted adjacency (row, col, data), the normalization kind the tree itself uses for
the diffusion step, the frozen target path and the frozen Stage2 SID path.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

REPO = Path(__file__).resolve().parents[3]
MOTIF = sys.argv[1] if len(sys.argv) > 1 else ""
TREES = {
    "wedge": "TIGER_2018_graphwedge_geokernel_v22_rq",
    "m4": "TIGER_2018_graphm4_geokernel_v20_rq",
    "m3": "TIGER_2018_graphm3_geokernel_v23_rq",
    "recip": "TIGER_2018_graphrecip_geokernel_v23_rq",
    "ffl": "TIGER_2018_graphffl_geokernel_v23_rq",
}
SID_RUNS = {
    "wedge": "stage2_78c61f22fc7b4f4cb5f905fdc5f305d6",
    "m4": "stage2_0ea980d6231c447cbe76278d82c7367e",
    "m3": "stage2_1b0ea505654247c9a775cc3b706c3112",
    "recip": "stage2_2a9c8e97e6b0424a886855bc812e6728",
    "ffl": "stage2_bd6f081ec34c49bb968de9fcb4b30b71",
}
TARGETS = {
    "wedge": ("results", "research", "issue834", "graphwedge_geokernel_v22_coords.npz"),
    "m4": ("results", "research", "issue827", "graphm4_geokernel_v20_coords.npz"),
    "m3": ("results", "research", "issue839", "graphm3_geokernel_v23_coords.npz"),
    "recip": ("results", "research", "issue843", "graphrecip_geokernel_v23_coords.npz"),
    "ffl": ("results", "research", "issue846", "graphffl_geokernel_v23_coords.npz"),
}
BATCH = float(TREES.get(MOTIF, "") != "")
if MOTIF not in TREES:
    raise SystemExit(f"unknown motif {MOTIF!r}; use one of {sorted(TREES)}")

TREE = REPO / "stage2_RQ-VAE" / TREES[MOTIF]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(TREE))


def wedge_adjacency():
    import geokernel_v22_wedge as GK
    import graphwedge as GM

    graph = GM.load_undirected(REPO.joinpath(*GM.GRAPH_REL))
    cal = GK.load_calibration()
    a = GM.motif_matrix(graph)[0]
    rows, cols, blocks = GK._edge_block_distances(a, cal)
    sigmas = tuple(float(np.quantile(blocks[:, k], 0.5)) for k in range(GK.CD.BLOCKS))
    out, weights = GK.weighted_adjacency(a, blocks, sigmas, cal["curvatures"], float(cal["gain"]))
    return out, cal, "sym"


def square_adjacency():
    import geokernel_v20_m4 as GK
    import graphm4 as GM4

    graph = GK.GC.load_adjacency()
    cal = GK.load_calibration()
    a = GM4.square_motif_adjacency(graph)
    rows, cols, blocks = GK._edge_block_distances(a, cal)
    sigmas = tuple(float(np.quantile(blocks[:, k], 0.5)) for k in range(GK.CD.BLOCKS))
    out, weights = GK.weighted_adjacency(a, blocks, sigmas, cal["curvatures"], float(cal["gain"]))
    return out, cal, "sym"


def triangle_adjacency():
    import geokernel_v23_m3 as GK
    import graphm3 as GM3

    graph = GK.GC.load_adjacency()
    cal = GK.load_calibration()
    a = GM3.triangle_adjacency(graph)
    rows, cols, blocks = GK._edge_block_distances(a, cal)
    sigmas = tuple(float(np.quantile(blocks[:, k], 0.5)) for k in range(GK.CD.BLOCKS))
    out, weights = GK.weighted_adjacency(a, blocks, sigmas, cal["curvatures"], float(cal["gain"]))
    return out, cal, "sym"


def recip_adjacency():
    import geokernel_v23_recip as GK
    import graphrecip as GR

    graph = GR.load_forward(REPO.joinpath(*GR.FORWARD_REL))
    cal = GK.load_calibration()
    a = GR.motif_matrix(graph)[0]
    rows, cols, blocks = GK._edge_block_distances(a, cal)
    sigmas = tuple(float(np.quantile(blocks[:, k], 0.5)) for k in range(GK.CD.BLOCKS))
    out, weights = GK.weighted_adjacency(a, blocks, sigmas, cal["curvatures"], float(cal["gain"]))
    return out, cal, "sym"


def ffl_adjacency():
    import geokernel_v23_ffl as GK
    import graphffl as GF

    graph = GF.load_forward(REPO.joinpath(*GF.FORWARD_REL))
    cal = GK.load_calibration()
    out, weights, sigmas, asym = GK.directed_kernel_adjacency(graph, cal)
    return out, cal, "left"


BUILDERS = {
    "wedge": wedge_adjacency,
    "m4": square_adjacency,
    "m3": triangle_adjacency,
    "recip": recip_adjacency,
    "ffl": ffl_adjacency,
}
out, cal, norm = BUILDERS[MOTIF]()
out = sparse.csr_matrix(out).astype(np.float64)
out.sum_duplicates()
if np.any(out.diagonal() != 0.0):
    raise SystemExit("weighted adjacency has a non-zero diagonal")
if np.any(out.data <= 0) or not np.isfinite(out.data).all():
    raise SystemExit("weighted adjacency has a non-positive entry")
meta = {
    "schema": "genrec.issue849.motif_adjacency/1",
    "motif": MOTIF,
    "tree": TREES[MOTIF],
    "normalization": norm,
    "nnz": int(out.nnz),
    "shape": [int(out.shape[0]), int(out.shape[1])],
    "curvatures": [float(x) for x in np.asarray(cal["curvatures"])],
    "gain": float(cal["gain"]),
    "calibration_sha256": cal.get("sha256"),
    "target_rel": list(TARGETS[MOTIF]),
    "sid_path": str(
        REPO / "results/stage2_RQ-VAE/_runs" / SID_RUNS[MOTIF] / TREES[MOTIF] / "result/item_sids.json"
    ),
}
path = REPO / "results/research/issue849" / f"adj_{MOTIF}.npz"
np.savez_compressed(
    path,
    rows=np.repeat(np.arange(out.shape[0], dtype=np.int64), np.diff(out.indptr)),
    cols=np.asarray(out.indices, dtype=np.int64),
    data=np.asarray(out.data, dtype=np.float64),
    meta=np.asarray(json.dumps(meta)),
)
print(json.dumps({"written": str(path), **meta}, indent=2))
