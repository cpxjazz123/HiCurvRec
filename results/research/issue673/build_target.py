from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(".").resolve()
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphm3_simplicialcurv_rq"
sys.path.insert(0, str(TREE))
import simplicial_m3 as K
import graphm3 as GM3

graph = K.GC.load_adjacency(K.GC.repo_root().joinpath(*K.GC.GRAPH_REL))
ids = np.asarray(np.load(K.GC.repo_root().joinpath(*K.GC.ITEMS_REL), allow_pickle=False), dtype=np.int64)
arrays, identity = K.build_target(graph, ids)
target, ident = K.save_target(
    arrays, identity,
    target_path=ROOT / "results/research/issue673/graphm3_simplicialcurv_coords.npz",
    identity_path=ROOT / "results/research/issue673/graphm3_simplicialcurv_identity.json",
)
base = GM3.build_arrays(graph, ids)
zero, zero_identity = K.build_target(graph, ids, lambda_override=0.0)
eq = {k: bool(np.array_equal(np.asarray(zero[k]), np.asarray(base[k])))
      for k in ("raw", "coords", "mu", "sd", "valid", "item_ids", "content_digest")}
print(json.dumps({
    "target": str(target),
    "sha256": K._sha256(target),
    "identity": str(ident),
    "lambda": identity["lambda"],
    "faces": identity["faces"],
    "wT": identity.get("face_weight_mean"),
    "spectral_diff": identity.get("relative_spectral_diff"),
    "zero_curve_all_equal": all(eq.values()),
    "zero_curve_eq": eq,
    "zero_lambda": zero_identity["lambda"],
}, indent=2))
