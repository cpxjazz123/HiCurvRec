"""Freeze the issue #503 candidate/baseline provenance (file hashes and diff)."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
BASELINE = ROOT / "stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq"
CANDIDATE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphm3w_rq"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def files(tree: Path) -> dict[str, str]:
    out = {}
    for path in sorted(tree.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        out[str(path.relative_to(tree))] = sha256(path)
    return out


def main() -> None:
    baseline_commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                     capture_output=True, text=True, check=True).stdout.strip()
    base, cand = files(BASELINE), files(CANDIDATE)
    changed = sorted(name for name in set(base) & set(cand) if base[name] != cand[name])
    added = sorted(set(cand) - set(base))
    removed = sorted(set(base) - set(cand))
    report = {
        "schema": "genrec.issue503.provenance/1",
        "baseline": str(BASELINE.relative_to(ROOT)),
        "baseline_commit": baseline_commit,
        "candidate": str(CANDIDATE.relative_to(ROOT)),
        "baseline_files": base,
        "candidate_files": cand,
        "changed": changed,
        "added": added,
        "removed": removed,
        "engineering_note": (
            "candidate _repo_root marker strengthened for immutable _runs paths; "
            "the joint triangle + induced open-wedge diffusion target replaces the "
            "issue #378 diffusion target; graphcoord.py only gains the declared "
            "target identity constants"
        ),
    }
    out = ROOT / "results/research/issue503/PROVENANCE.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"baseline_commit": baseline_commit, "changed": changed,
                      "added": added, "removed": removed}, indent=1))


if __name__ == "__main__":
    main()
