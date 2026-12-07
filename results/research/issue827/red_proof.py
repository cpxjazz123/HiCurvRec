"""TDD red proof for issue #827: the v11 m4 kernel lacks the v20 score transition."""
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v11_rq"))
import geokernel_v11_m4 as K11  # noqa: E402

checks = {
    "spec: curvature-anisotropy score transition exists": hasattr(K11, "score_transition"),
    "spec: transition constants exist": hasattr(K11, "TRANSITION_LOW") and hasattr(K11, "TRANSITION_WIDTH"),
}
print({"v11_attributes": [name for name in ("score_transition", "TRANSITION_LOW", "TRANSITION_WIDTH")
                         if hasattr(K11, name)]})
for name, passed in checks.items():
    print(("PASS " if passed else "FAIL ") + name)
if all(checks.values()):
    raise SystemExit("v11 unexpectedly satisfies the v20 specs; red proof invalid")
print("RED confirmed: the #787 v11 m4 kernel has no score-composition transition")
