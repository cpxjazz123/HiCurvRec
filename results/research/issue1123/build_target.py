from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_v51_compheat_rq"
sys.path.insert(0, str(TREE))
import graphrecip as GR, compheat as CH

def main():
    graph = GR.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz")
    ids = np.asarray(np.load(ROOT / "assets/behavior_graph_2018/item_ids.npy", allow_pickle=False), dtype=np.int64)
    t0 = time.time()
    arrays, identity = CH.build_target(graph, ids)
    print("build_seconds", time.time() - t0, flush=True)
    target, ident = CH.save_target(arrays, identity)
    print("target", target.relative_to(ROOT))
    print("identity", ident.relative_to(ROOT))
    print("sha", CH._sha256(target))
    print("digest", str(np.asarray(arrays["content_digest"]).item()))
    print("valid", int(np.asarray(arrays["valid"]).sum()))
    for key in ("components", "heat_time", "mean_abs_edge_curvature", "beta_min", "beta_max", "beta_mean", "beta_zero_components"):
        print(key, identity[key])

if __name__ == "__main__":
    main()
