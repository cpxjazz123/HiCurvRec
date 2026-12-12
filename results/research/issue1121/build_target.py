from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_v50_nonzeroheat_rq"
sys.path.insert(0, str(TREE))
import graphrecip as GR, nonzero_heat as NH

def main():
    graph = GR.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz")
    ids = np.asarray(np.load(ROOT / "assets/behavior_graph_2018/item_ids.npy", allow_pickle=False), dtype=np.int64)
    t0 = time.time()
    arrays, identity = NH.build_target(graph, ids)
    print("build_seconds", time.time() - t0, flush=True)
    target, ident = NH.save_target(arrays, identity)
    print("target", target.relative_to(ROOT))
    print("identity", ident.relative_to(ROOT))
    print("sha", NH._sha256(target))
    print("digest", str(np.asarray(arrays["content_digest"]).item()))
    print("valid", int(np.asarray(arrays["valid"]).sum()))
    for key in ("zero_modes", "nonzero_modes", "selected_nonzero", "zero_weight_min", "zero_weight_max", "lambda_zero_max", "lambda_nonzero_min", "lambda_nonzero_max", "weight_nonzero_min", "weight_nonzero_max", "heat_time"):
        print(key, identity[key])

if __name__ == "__main__":
    main()
