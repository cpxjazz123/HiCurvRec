from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_unifiedcurv_v3_rq"
sys.path.insert(0, str(TREE))
import graphrecip as GREC
import unifiedkernel_v3 as UK

def main():
    graph = GREC.load_forward(ROOT.joinpath(*GREC.FORWARD_REL))
    ids = np.asarray(np.load(ROOT.joinpath(*GREC.GC.ITEMS_REL), allow_pickle=False), dtype=np.int64)
    calibration = UK.load_calibration()
    arrays, identity = UK.build_target(graph, ids, calibration=calibration)
    target, ident = UK.save_target(arrays, identity)
    print(json.dumps({
        "target": str(target), "target_sha256": UK._sha256(target),
        "identity": str(ident), "digest": str(arrays["content_digest"]),
        "valid": int(np.asarray(arrays["valid"]).sum()),
        "curvatures": identity["curvatures"], "gain": identity["gain"],
        "sigma_negative_fine": identity["sigma_negative_fine"], "sigma_negative_coarse": identity["sigma_negative_coarse"], "sigma_positive_fine": identity["sigma_positive_fine"], "sigma_positive_coarse": identity["sigma_positive_coarse"],
        "kernel_min": identity["kernel_min"], "kernel_q25": identity["kernel_q25"],
        "kernel_q50": identity["kernel_q50"], "kernel_q75": identity["kernel_q75"],
        "kernel_max": identity["kernel_max"], "kernel_mean": identity["kernel_mean"],
        "enhanced_share": identity["enhanced_share"], "damped_share": identity["damped_share"],
        "kernel_active": identity["kernel_active"],
        "kernel_weight_all_one": identity["kernel_weight_all_one"],
    }, indent=2))

if __name__ == "__main__":
    main()
