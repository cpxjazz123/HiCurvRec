from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(".").resolve()
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphffl_overlapdamp_v2_rq"
sys.path.insert(0, str(TREE))
import riccikernel_ffl as K
import graphffl as GF

graph = GF.load_forward(K.GC.repo_root().joinpath(*GF.FORWARD_REL))
ids = np.asarray(np.load(K.GC.repo_root().joinpath(*K.GC.ITEMS_REL), allow_pickle=False), dtype=np.int64)
calibration = K.load_calibration()
arrays, identity = K.build_target(graph, ids, calibration=calibration)
target, ident = K.save_target(
    arrays,
    identity,
    target_path=ROOT / "results/research/issue665/graphffl_overlapdamp_v2_coords.npz",
    identity_path=ROOT / "results/research/issue665/graphffl_overlapdamp_v2_identity.json",
)
base = GF.build_arrays(graph, ids)
a = GF.motif_matrix(graph)[0]
zero_kernel = K.kernel_adjacency(
    a, np.zeros(4), calibration["raw"], calibration["block_scales"],
    beta_minus=0.0, beta_plus=0.0,
)
zero_arrays, _ = K._build_arrays_baseline(zero_kernel, ids)
eq_zero = {k: bool(np.array_equal(np.asarray(zero_arrays[k]), np.asarray(base[k])))
           for k in ("raw", "coords", "mu", "sd", "valid", "item_ids", "content_digest")}
eq = {k: bool(np.array_equal(np.asarray(arrays[k]), np.asarray(base[k])))
      for k in ("raw", "coords", "mu", "sd", "valid", "item_ids", "content_digest")}
print(json.dumps({
    "target": str(target),
    "sha256": K._sha256(target),
    "identity": str(ident),
    "mechanism_eq_base": eq,
    "zero_curve_eq": eq_zero,
    "zero_curve_all_equal": all(eq_zero.values()),
    "curvatures": identity["curvatures"],
    "beta_minus": identity["beta_minus"],
    "beta_plus": identity["beta_plus"],
    "jaccard": {k: identity[k] for k in ("jaccard_q10", "jaccard_q50", "jaccard_q90", "jaccard_mean")},
    "kernel_sph": {k: identity[k] for k in ("kernel_sph_min", "kernel_sph_max", "kernel_sph_mean")},
    "kernel_weight_mean": identity["kernel_weight_mean"],
    "motif_edges": identity["motif_edges"],
    "valid_nodes": int(np.asarray(arrays["valid"]).sum()),
}, indent=2))
