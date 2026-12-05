"""Five mechanism mutations for issue #683; each must make the directed tests fail."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "stage2_RQ-VAE" / "TIGER_2018_graphffl_directedcurv_rq"
WORK = REPO / "results" / "research" / "issue683" / "_mutation_tree"
PY = "/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9"

MUTATIONS = {
    "no_straight_through_alpha": (
        "return clamped + (theta - theta.detach())",
        "return clamped",
    ),
    "mix_missing_minus_t0": (
        "return t0 + alpha * (exp_map(directed, c) - t0)",
        "return t0 + alpha * exp_map(directed, c)",
    ),
    "exp_c0_forward_only": (
        "return z - c * z * r2 / 6.0",
        "return z",
    ),
    "curvature_ignored": (
        "return c_max * torch.tanh(theta)",
        "return torch.zeros_like(theta)",
    ),
    "target_ignores_mix": (
        "return t0 + alpha * (exp_map(directed, c) - t0)",
        "return t0",
    ),
}


def main() -> int:
    rows = []
    selected = [
        "tests/test_directed.py::test_alpha_zero_is_bitwise_t0",
        "tests/test_directed.py::test_alpha_has_straight_through_gradient_at_zero",
        "tests/test_directed.py::test_c_has_gradient_when_gate_is_open",
        "tests/test_directed.py::test_exp_c_zero_is_identity_and_continuous",
        "tests/test_directed.py::test_alpha_straight_through_below_zero",
        "tests/test_directed.py::test_alpha_one_with_c_zero_is_the_directed_embedding",
    ]
    for name, (old, new) in MUTATIONS.items():
        if WORK.exists():
            shutil.rmtree(WORK)
        shutil.copytree(SRC, WORK, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "logs"))
        path = WORK / "model" / "directed.py"
        text = path.read_text(encoding="utf-8")
        if old not in text:
            raise SystemExit("mutation target missing: " + name)
        path.write_text(text.replace(old, new, 1), encoding="utf-8")
        completed = subprocess.run([PY, "-m", "pytest", *selected, "-q"], cwd=WORK,
                                   capture_output=True, text=True, timeout=300)
        detected = completed.returncode != 0
        rows.append({"mutation": name, "detected": detected, "exit": completed.returncode})
        print(name, "DETECTED" if detected else "MISSED", flush=True)
    shutil.rmtree(WORK, ignore_errors=True)
    print({"total": len(rows), "detected": sum(row["detected"] for row in rows)})
    return 0 if all(row["detected"] for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
