"""Build the Issue #570 signed Ricci double-kernel target."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
TREE = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(TREE)); sys.path.insert(0, str(TREE / "stage2_RQ-VAE/TIGER_2018_graphwedge_riccisigned_rq"))
import riccikernel as CK, graphcoord as GC, graphwedge as GW

def main():
    graph = GW.load_undirected(GC.repo_root().joinpath(*GW.GRAPH_REL))
    item_ids = np.load(GC.repo_root().joinpath(*GC.ITEMS_REL))
    calibration = CK.load_calibration()
    arrays, identity = CK.build_target(graph, item_ids, calibration=calibration)
    target, identity_path = CK.save_target(arrays, identity)
    print(json.dumps({"target": str(target), "target_sha256": CK._sha256(target),
        "identity": str(identity_path), "content_digest": str(arrays["content_digest"]),
        "valid": int(np.asarray(arrays["valid"]).sum()), "curvatures": calibration["curvatures"].tolist(),
        "gain": identity["gain"], "beta_minus": identity["beta_minus"], "beta_plus": identity["beta_plus"],
        "sigma_fine": identity["sigma_fine"], "sigma_coarse": identity["sigma_coarse"],
        "kernel_hyp_min": identity["kernel_hyp_min"], "kernel_hyp_max": identity["kernel_hyp_max"],
        "kernel_sph_min": identity["kernel_sph_min"], "kernel_sph_max": identity["kernel_sph_max"],
        "kernel_weight_min": identity["kernel_weight_min"], "kernel_weight_max": identity["kernel_weight_max"],
        "kernel_weight_mean": identity["kernel_weight_mean"], "motif_edges": identity["motif_edges"]}, indent=2))

if __name__ == "__main__": main()
