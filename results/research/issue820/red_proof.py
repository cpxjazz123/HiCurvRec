"""TDD red proof for issue #820: the v18 specs fail on the #773 v9 FFL implementation.

#773/#774 use a fixed tanh amplitude with no Gaussian regime weight/gate and no
balanced branch.  v18 requires alpha(rho), gate(rho), the constant 0.5 s_global and
the cap-scaled f_bal map.  Run with the Stage2 interpreter from the repo root.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_rq"))
import geokernel_ffl as K9  # noqa: E402

cal = K9.load_calibration()
c = np.asarray(cal["curvatures"])
checks = {
    "spec: Gaussian regime weight alpha(rho) exists": hasattr(K9, "asymmetry"),
    "spec: parameter-free gate 1-exp(-max(rho-1,0)^2) exists": hasattr(K9, "signed_local_gate"),
    "spec: balanced cap WEDGE_GAIN_REF/g exists": hasattr(K9, "balanced_cap"),
}
print({"v9_attributes": [name for name in ("asymmetry", "signed_local_gate", "balanced_cap")
                         if hasattr(K9, name)]})
for name, passed in checks.items():
    print(("PASS " if passed else "FAIL ") + name)
if all(checks.values()):
    raise SystemExit("v9 unexpectedly satisfies the v18 specs; red proof invalid")
print("RED confirmed: the #773 v9 kernel has no regime weight/gate/balanced cap")
