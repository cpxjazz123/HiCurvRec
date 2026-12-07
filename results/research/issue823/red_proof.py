"""TDD red proof for issue #823: the v18 kernel lacks the v19 anisotropy blend."""
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v18_rq"))
import geokernel_v18_ffl as K18  # noqa: E402

checks = {
    "spec: curvature anisotropy statistic exists": hasattr(K18, "anisotropy"),
    "spec: parameter-free balanced blend exists": hasattr(K18, "balanced_blend"),
    "spec: anisotropy power is documented": hasattr(K18, "ANISOTROPY_POWER"),
}
print({"v18_attributes": [name for name in ("anisotropy", "balanced_blend", "ANISOTROPY_POWER")
                         if hasattr(K18, name)]})
for name, passed in checks.items():
    print(("PASS " if passed else "FAIL ") + name)
if all(checks.values()):
    raise SystemExit("v18 unexpectedly satisfies the v19 specs; red proof invalid")
print("RED confirmed: the #822 v18 kernel has no curvature-anisotropy blend")
