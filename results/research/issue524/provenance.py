"""Freeze the issue #524 candidate/baseline provenance."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
BASELINE = ROOT / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq"
CANDIDATE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphm3_curvchart_rq"
OUT = ROOT / "results/research/issue524/PROVENANCE.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def files(tree: Path) -> dict[str, str]:
    out = {}
    for path in sorted(tree.rglob("*")):
        if (not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc"
                or ".pytest_cache" in path.parts):
            continue
        out[str(path.relative_to(tree))] = sha256(path)
    return out


def main() -> None:
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    base, cand = files(BASELINE), files(CANDIDATE)
    report = {
        "schema": "genrec.issue524.provenance/1",
        "baseline": str(BASELINE.relative_to(ROOT)),
        "baseline_commit": commit,
        "candidate": str(CANDIDATE.relative_to(ROOT)),
        "baseline_files": base,
        "candidate_files": cand,
        "changed": sorted(n for n in set(base) & set(cand) if base[n] != cand[n]),
        "added": sorted(set(cand) - set(base)),
        "removed": sorted(set(base) - set(cand)),
        "engineering_note": ("native Euclidean RQLayer and decoder preserved; the curved object is the "
                             "energy-preserving involutive product chart (curvchart.py) inside the model; "
                             "calibration/readout changes are in the trainer"),
    }
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"baseline_commit": commit, "changed": report["changed"],
                      "added": report["added"], "removed": report["removed"]}, indent=1))


if __name__ == "__main__":
    main()
