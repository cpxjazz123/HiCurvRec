from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_v56_formannorm_rq"
sys.path.insert(0, str(TREE))
import graphrecip as GR, formannorm as FN

def main():
    graph = GR.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz")
    ids = np.asarray(np.load(ROOT / "assets/behavior_graph_2018/item_ids.npy", allow_pickle=False), dtype=np.int64)
    t0 = time.time(); arrays, identity = FN.build_target(graph, ids)
    print("build_seconds", time.time() - t0, flush=True)
    target, ident = FN.save_target(arrays, identity)
    print("target", target.relative_to(ROOT)); print("identity", ident.relative_to(ROOT))
    print("sha", FN._sha256(target)); print("digest", str(np.asarray(arrays["content_digest"]).item()))
    for key in ("components","beta_min","beta_max","beta_mean","beta_zero_components","zero_mode_projection_error","zero_mode_projection_error_after_standardize","valid","heat_time","forman_scale","mean_abs_edge_curvature"):
        print(key, identity[key])
if __name__ == "__main__": main()
