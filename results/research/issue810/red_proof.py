"""TDD red proof for issue #810: the v17 specs fail on the v16 implementation.

Run with the Stage2 interpreter from the repo root.  This is the red state that motivated the
v17 kernel changes; the green state is the candidate tree's pytest run (PYTEST.log).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v16_rq"))
import geokernel_v16_recip as K16  # noqa: E402

cal = K16.load_calibration()
c = np.asarray(cal["curvatures"])
alpha = K16.asymmetry(c)
norm_eff = K16.NORM_WEIGHT
checks = {
    "spec: alpha < 1e-6 at rho=5.248 (no residual 7.5% blend)": alpha < 1e-6,
    "spec: gated norm weight is 0 on heavy negative mass": norm_eff < 1e-6,
}
print({"v16_alpha": alpha, "v16_norm_weight_effective": norm_eff})
for name, passed in checks.items():
    print(("PASS " if passed else "FAIL ") + name)
if all(checks.values()):
    raise SystemExit("v16 unexpectedly satisfies the v17 specs; red proof invalid")
print("RED confirmed: v16 violates the two v17 specs")
