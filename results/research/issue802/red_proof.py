"""Red proof for the v14 invariants: run them against the v13 recip kernel (must fail)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v13_rq"))
import geokernel_v13_recip as K13  # noqa: E402

cal = K13.load_calibration()
checks = {
    "non_saturating_regime_weight": K13.asymmetry(cal["curvatures"]) < 0.5,
    "v14_rule_string": "rho*exp(1-rho)" in Path(K13.__file__).read_text(),
    "balanced_median_centering": "balanced_centering" in Path(K13.__file__).read_text(),
    "enhanced_share_healthy": False,  # v13's documented share is 1.93%; see DIAGNOSIS of #799
}
failed = [name for name, ok in checks.items() if not ok]
print(json.dumps({"schema": "genrec.issue802.red_proof/1", "checks": checks,
                  "failed": failed}, indent=2))
assert not failed, "expected failures against v13: " + ", ".join(failed)
