from __future__ import annotations
import json
import sys
import time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_v57_formanstd_rq"
sys.path.insert(0, str(TREE))
import formanstd as FS
import graphrecip as GR

def main():
    start = time.time()
    graph = GR.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz")
    with np.load(ROOT / "results/research/issue956/graphrecip_k64_base_coords.npz", allow_pickle=False) as d:
        ids = np.asarray(d["item_ids"], dtype=np.int64)
    arrays, identity = FS.build_target(graph, ids)
    target, ident = FS.save_target(arrays, identity)
    copied = ROOT / "results/research/issue1137/TARGET_IDENTITY.json"
    copied.write_text(ident.read_text())
    identity = json.loads(copied.read_text())
    print(json.dumps({"seconds": time.time() - start, "target": str(target),
                      "identity": str(copied), "sha": identity["target_sha256"],
                      "digest": identity["content_digest"],
                      "components": identity["components"], "valid": identity["valid"],
                      "forman_scale": identity["forman_scale"],
                      "forman_signed": [identity["forman_signed_min"], identity["forman_signed_max"], identity["forman_signed_mean"]],
                      "t": [identity["t_component_min"], identity["t_component_max"], identity["t_component_mean"], identity["t_component_var"]],
                      "beta": [identity["beta_min"], identity["beta_max"], identity["beta_mean"]],
                      "edge_degree_spearman": identity["beta_edge_degree_spearman"],
                      "moved": [identity["coverage_moved_items"], identity["moved_fraction"]],
                      "quality": identity["quality_gate"]},
                     indent=2))

if __name__ == "__main__":
    main()
