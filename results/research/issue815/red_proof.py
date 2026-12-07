"""TDD red proof for issue #815: the v18 specs fail on the v17 implementation.

v17 already has the Gaussian alpha but gates the 0.5 s_global away; v18 requires the constant 0.5
weight. Run with the Stage2 interpreter from the repo root.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v17_rq"))
import geokernel_v17_recip as K17  # noqa: E402

cal = K17.load_calibration()
c = np.asarray(cal["curvatures"])
alpha = K17.asymmetry(c)
norm_eff = K17.effective_norm_weight(c)
checks = {
    "spec: alpha < 1e-6 at rho=5.248 (Gaussian regime weight)": alpha < 1e-6,
    "spec: norm_weight is the constant 0.5 on heavy negative mass": abs(norm_eff - 0.5) < 1e-6,
}
print({"v17_alpha": alpha, "v17_norm_weight_effective": norm_eff})
for name, passed in checks.items():
    print(("PASS " if passed else "FAIL ") + name)
if all(checks.values()):
    raise SystemExit("v17 unexpectedly satisfies the v18 specs; red proof invalid")
print("RED confirmed: v17 gates the 0.5 s_global stabiliser away")
