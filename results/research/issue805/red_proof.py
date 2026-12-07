"""Red proof for the v15 invariants: run them against the v14 recip kernel (must fail)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v14_rq"))
import geokernel_v14_recip as K14  # noqa: E402

cal = K14.load_calibration()
checks = {
    "signed_local_gate_exists": hasattr(K14, "signed_local_gate"),
    "effective_local_weight_exists": hasattr(K14, "effective_local_weight"),
    "signed_block_weights_negative": bool(np.any(K14.signed_block_weights(cal["curvatures"]) < 0))
    if hasattr(K14, "signed_block_weights") else False,
    "local_weight_ramped_at_recip": (K14.effective_local_weight(cal["curvatures"]) > 0.99)
    if hasattr(K14, "effective_local_weight") else False,
}
failed = [name for name, ok in checks.items() if not ok]
print(json.dumps({"schema": "genrec.issue805.red_proof/1", "checks": checks,
                  "failed": failed}, indent=2))
assert not failed, "expected failures against v14: " + ", ".join(failed)
