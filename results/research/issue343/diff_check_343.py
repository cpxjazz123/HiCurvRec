"""Issue #343: prove the new tree differs from the #342 candidate only by the documented change."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
NEW = REPO / "stage2_RQ-VAE/TIGER_2018_midpt75_rq"
OLD = REPO / "stage2_RQ-VAE/_archive/TIGER_2018_midpoint_rq"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    files = sorted(p.relative_to(NEW) for p in NEW.rglob("*")
                   if p.is_file() and "__pycache__" not in str(p) and p.suffix != ".pyc")
    report = {"schema": "genrec.issue343.diff/1", "files": {}, "changed": []}
    for rel in files:
        new_p, old_p = NEW / rel, OLD / rel
        if not old_p.is_file():
            report["files"][str(rel)] = "only_in_new"
            report["changed"].append(str(rel))
            continue
        if sha(new_p) == sha(old_p):
            report["files"][str(rel)] = "identical"
        else:
            report["files"][str(rel)] = "changed"
            report["changed"].append(str(rel))
    # the documented changes: ARM_NAME/ARM_VARIANT/BEHAVIOR_WEIGHT_MAX/behavior_weight in the trainer
    # and the target-file lookup in midpoint.py; every other file must be byte-identical
    expected = {"train_rqvae.py", "midpoint.py", "tests/test_behavior_weight.py"}
    unexpected = set(report["changed"]) - expected
    report["expected_changed"] = sorted(expected)
    report["unexpected_changed"] = sorted(unexpected)
    report["verdict"] = "PASS" if not unexpected else "FAIL"
    (OUT / "DIFF_343.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("changed", "expected_changed", "unexpected_changed", "verdict")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
