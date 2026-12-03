"""Provenance for issue #545: baseline -> candidate file identity."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
BASE = ROOT / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq"
NEW = ROOT / "stage2_RQ-VAE/TIGER_2018_graphm3_curvdiff_rq"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tree(root: Path) -> dict[str, str]:
    out = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            out[str(path.relative_to(root))] = sha(path)
    return out


def main() -> None:
    base = tree(BASE)
    new = tree(NEW)
    added = sorted(set(new) - set(base))
    removed = sorted(set(base) - set(new))
    changed = sorted(name for name in set(base) & set(new) if base[name] != new[name])
    commit = subprocess.check_output(["git", "-C", str(ROOT), "log", "-1", "--format=%H", "--",
                                      "stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq"],
                                     text=True).strip()
    payload = {
        "issue": 545,
        "baseline": "stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq",
        "candidate": "stage2_RQ-VAE/TIGER_2018_graphm3_curvdiff_rq",
        "baseline_commit": commit,
        "baseline_files": base,
        "candidate_files": new,
        "added_vs_baseline": added,
        "removed_vs_baseline": removed,
        "changed_vs_baseline": changed,
        "frozen_inputs": {
            "train.parquet": "813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790",
            "undirected.npz": "21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b",
            "item_ids.npy": "d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d",
            "metadata.json": "7b6ccc7f6d78498aad8a269cddfd0b47bcd3467ffd9b211167c4352012c08fa2",
            "graphm3 target": "25cc820cd78e42cf8bedb408d5f6ffae6a440909a0653927a18f1c93e19c5ca1",
            "curvdiff target": "d9d4183b12f0a5fec5f12310175e51e33b58591ad30db25e9dd192be126b3337",
        },
    }
    out = ROOT / "results/research/issue545/PROVENANCE.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"added": added, "changed": changed, "removed": removed,
                      "baseline_commit": commit}, indent=1))


if __name__ == "__main__":
    main()
