"""Freeze issue #715 candidate/source provenance (file hashes and diff)."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
BASELINE = ROOT / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq"
CANDIDATE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_signedgeo_v2_rq"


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
    changed = {name: [base[name], cand[name]] for name in sorted(set(base) & set(cand))
               if base[name] != cand[name]}
    added = sorted(set(cand) - set(base))
    removed = sorted(set(base) - set(cand))
    report = {
        "schema": "genrec.issue715.provenance/1",
        "baseline": str(BASELINE.relative_to(ROOT)),
        "baseline_commit": baseline_commit,
        "candidate": str(CANDIDATE.relative_to(ROOT)),
        "baseline_files": base,
        "candidate_files": cand,
        "changed": changed,
        "added": added,
        "removed": removed,
        "engineering_note": (
            "copied from stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq; only "
            "the arm identity, the squared-geodesic module/tests and the DDP smoke "
            "differ; the frozen baseline tree is untouched"
        ),
    }
    out = ROOT / "results/research/issue715/PROVENANCE.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"baseline_commit": baseline_commit, "changed": changed,
                      "added": added, "removed": removed}, indent=1))


if __name__ == "__main__":
    main()
