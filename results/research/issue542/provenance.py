"""Freeze the issue #542 candidate/baseline provenance and the diff vs #527."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
BASELINE = ROOT / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq"
PREVIOUS = ROOT / "stage2_RQ-VAE/TIGER_2018_graphm3_dualgyroiso_rq"
CANDIDATE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphm3_gyrocompose_rq"
OUT = ROOT / "results/research/issue542/PROVENANCE.json"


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
    base, cand, prev = files(BASELINE), files(CANDIDATE), files(PREVIOUS)
    report = {
        "schema": "genrec.issue542.provenance/1",
        "baseline": str(BASELINE.relative_to(ROOT)),
        "previous": str(PREVIOUS.relative_to(ROOT)),
        "baseline_commit": commit,
        "candidate": str(CANDIDATE.relative_to(ROOT)),
        "baseline_files": base,
        "candidate_files": cand,
        "previous_files": prev,
        "changed_vs_baseline": sorted(n for n in set(base) & set(cand) if base[n] != cand[n]),
        "added_vs_baseline": sorted(set(cand) - set(base)),
        "changed_vs_previous": sorted(n for n in set(prev) & set(cand) if prev[n] != cand[n]),
        "added_vs_previous": sorted(set(cand) - set(prev)),
        "engineering_note": ("untouched Euclidean encoder/RQLayer(including L3 Sinkhorn)/decoder; "
                             "only RQLayer.forward gains an optional return_levels keyword "
                             "with unchanged default; the three level codes are composed by "
                             "ordered Mobius gyro-addition with signed product-manifold "
                             "curvature and an exact energy projection"),
    }
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"baseline_commit": commit,
                      "changed_vs_baseline": report["changed_vs_baseline"],
                      "changed_vs_previous": report["changed_vs_previous"],
                      "added_vs_previous": report["added_vs_previous"]}, indent=1))


if __name__ == "__main__":
    main()
