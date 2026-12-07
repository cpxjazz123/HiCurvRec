"""Red proof for the recip v13 invariants: run them against the recip v9 kernel (must fail)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v9_rq"))
import geokernel_v9_recip as K9  # noqa: E402

checks = {
    "balanced_cap_exists": hasattr(K9, "balanced_cap"),
    "wedge_gain_ref_constant": getattr(K9, "WEDGE_GAIN_REF", None) == 0.40509366091111926,
    "robust_scale_exists": hasattr(K9, "robust_scale"),
    "no_tanh_map": "tanh" not in Path(K9.__file__).read_text(),
    "has_score_with_full_distance": hasattr(K9, "score"),
}
failed = [name for name, ok in checks.items() if not ok]
print(json.dumps({"schema": "genrec.issue799.red_proof/1", "checks": checks,
                  "failed": failed}, indent=2))
assert not failed, "expected failures against v9: " + ", ".join(failed)
