"""TDD red proof for issue #826: the v19 kernel lacks the v20 score transition."""
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v19_rq"))
import geokernel_v19_ffl as K19  # noqa: E402

checks = {
    "spec: curvature-anisotropy score transition exists": hasattr(K19, "score_transition"),
    "spec: transition constants exist": hasattr(K19, "TRANSITION_LOW") and hasattr(K19, "TRANSITION_WIDTH"),
}
print({"v19_attributes": [name for name in ("score_transition", "TRANSITION_LOW", "TRANSITION_WIDTH")
                         if hasattr(K19, name)]})
for name, passed in checks.items():
    print(("PASS " if passed else "FAIL ") + name)
if all(checks.values()):
    raise SystemExit("v19 unexpectedly satisfies the v20 specs; red proof invalid")
print("RED confirmed: the #823 v19 kernel has no score-composition transition")
