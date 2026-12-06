from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_overlapdamp_v2_rq"
sys.path.insert(0, str(TREE))
import graphrecip as GREC
import recipkernel as RK


def main():
    graph = GREC.load_forward(ROOT.joinpath(*GREC.FORWARD_REL))
    ids = np.asarray(np.load(ROOT.joinpath(*GREC.GC.ITEMS_REL), allow_pickle=False), dtype=np.int64)
    calibration = RK.load_calibration()
    arrays, identity = RK.build_target(graph, ids, calibration=calibration)
    target, ident = RK.save_target(arrays, identity)
    payload = {
        "target": str(target), "target_sha256": RK._sha256(target),
        "identity": str(ident), "digest": str(arrays["content_digest"]),
        "valid": int(np.asarray(arrays["valid"]).sum()),
        "curvatures": identity["curvatures"], "gain": identity["gain"],
        "beta_minus": identity["beta_minus"], "beta_plus": identity["beta_plus"],
        "kernel_active": identity["kernel_active"],
        "kernel_weight_all_one": identity["kernel_weight_all_one"],
        "sigma_fine": identity["sigma_fine"], "sigma_coarse": identity["sigma_coarse"],
        "positive_sigma_fine": identity["positive_sigma_fine"],
        "positive_sigma_coarse": identity["positive_sigma_coarse"],
        "jaccard_q10": identity["jaccard_q10"], "jaccard_q50": identity["jaccard_q50"],
        "jaccard_q90": identity["jaccard_q90"], "jaccard_mean": identity["jaccard_mean"],
        "kernel_sph_min": identity["kernel_sph_min"], "kernel_sph_max": identity["kernel_sph_max"],
        "kernel_sph_mean": identity["kernel_sph_mean"],
        "kernel_weight_min": identity["kernel_weight_min"],
        "kernel_weight_max": identity["kernel_weight_max"],
        "kernel_weight_mean": identity["kernel_weight_mean"],
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
