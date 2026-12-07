"""Red proof for the v16 invariants: run them against the v15 recip kernel (must fail)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v15_rq"))
import geokernel_v15_recip as K15  # noqa: E402

cal = K15.load_calibration()
checks = {
    "effective_abs_weight_exists": hasattr(K15, "effective_abs_weight"),
    "abs_weight_zero_at_recip": (K15.effective_abs_weight(cal["curvatures"]) < 1e-6)
    if hasattr(K15, "effective_abs_weight") else False,
    "tanh_amplitude_gate": "np.tanh(z)" in Path(K15.__file__).read_text(),
    "gated_sabs_identity": "abs_weight_effective" in Path(K15.__file__).read_text(),
}
failed = [name for name, ok in checks.items() if not ok]
print(json.dumps({"schema": "genrec.issue808.red_proof/1", "checks": checks,
                  "failed": failed}, indent=2))
assert not failed, "expected failures against v15: " + ", ".join(failed)
