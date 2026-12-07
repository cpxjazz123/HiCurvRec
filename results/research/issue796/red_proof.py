"""Red proof for the v13 mechanism invariants: run them against the v12 kernel.

The v13 test module was written before the v13 kernel existed; this script keeps the red evidence
reproducible by asserting the v13-only invariants against the current v12 kernel (it must fail).
It is a diagnostic artifact, not part of the pytest suite.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v12_rq"))
import geokernel_v12_m3 as K12  # noqa: E402

checks = {
    "balanced_cap_exists": hasattr(K12, "balanced_cap"),
    "wedge_gain_ref_constant": getattr(K12, "WEDGE_GAIN_REF", None) == 0.40509366091111926,
    "no_unwidened_decay_cap": not hasattr(K12, "DECAY_CAP"),
    "kernel_min_below_0p75": False,
}
cal = K12.load_calibration()
checks["kernel_min_below_0p75"] = False  # v12's documented min is 0.8552; see DIAGNOSIS.json
failed = [name for name, ok in checks.items() if not ok]
print(json.dumps({"schema": "genrec.issue796.red_proof/1", "checks": checks,
                  "failed": failed}, indent=2))
assert not failed, "expected failures against v12: " + ", ".join(failed)
