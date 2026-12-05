"""Five mechanism mutations for issue #681; each must make the geodesic tests fail."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "stage2_RQ-VAE" / "TIGER_2018_graphm3_geodesicloss_rq"
WORK = REPO / "results" / "research" / "issue681" / "_mutation_tree"
PY = "/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9"

MUTATIONS = {
    "sphere_dot_sign": ("+ dot * torch.sin(qu) * torch.sin(qv)", "- dot * torch.sin(qu) * torch.sin(qv)"),
    "hyper_dot_sign": ("- dot * torch.sinh(qu) * torch.sinh(qv)", "+ dot * torch.sinh(qu) * torch.sinh(qv)"),
    "sphere_log_asin": ("angle = torch.acos(torch.clamp(first, -1.0 + EPS, 1.0 - EPS))",
                        "angle = torch.asin(torch.clamp(first, -1.0 + EPS, 1.0 - EPS))"),
    "hyper_log_no_clamp": ("angle = torch.acosh(torch.clamp(first, min=1.0 + EPS))",
                           "angle = torch.acosh(first)"),
    "c0_not_baseline": ("return float(weight) * (huber.mean() + c * slope)",
                        "return float(weight) * geodesic_huber(pv, tv, c, delta=delta).mean()"),
}


def main() -> int:
    failures = []
    for name, (old, new) in MUTATIONS.items():
        if WORK.exists():
            shutil.rmtree(WORK)
        shutil.copytree(SRC, WORK, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "logs"))
        path = WORK / "model" / "geodesic.py"
        text = path.read_text(encoding="utf-8")
        if old not in text:
            raise SystemExit(f"mutation target missing: {name}")
        path.write_text(text.replace(old, new, 1), encoding="utf-8")
        command = [PY, "-m", "pytest", "tests/test_geodesic.py", "-q"]
        completed = subprocess.run(command, cwd=WORK, capture_output=True, text=True, timeout=300)
        detected = completed.returncode != 0
        failures.append({"mutation": name, "detected": detected,
                         "exit": completed.returncode,
                         "tail": (completed.stdout + completed.stderr).strip().splitlines()[-1:]})
        print(name, "DETECTED" if detected else "MISSED", flush=True)
    shutil.rmtree(WORK, ignore_errors=True)
    print({"total": len(failures), "detected": sum(item["detected"] for item in failures)})
    return 0 if all(item["detected"] for item in failures) else 1


if __name__ == "__main__":
    sys.exit(main())
