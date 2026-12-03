"""Provenance for issue #558: graphwedge -> IsoGeoAlignRQ."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
BASE = ROOT / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq"
NEW = ROOT / "stage2_RQ-VAE/TIGER_2018_graphwedge_isogeoalign_rq"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tree(root: Path) -> dict[str, str]:
    return {str(path.relative_to(root)): sha(path) for path in sorted(root.rglob("*"))
            if path.is_file() and "__pycache__" not in path.parts}


def main() -> None:
    base, new = tree(BASE), tree(NEW)
    added = sorted(set(new) - set(base))
    removed = sorted(set(base) - set(new))
    changed = sorted(name for name in set(base) & set(new) if base[name] != new[name])
    commit = subprocess.check_output(
        ["git", "-C", str(ROOT), "log", "-1", "--format=%H", "--",
         "stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq"], text=True).strip()
    payload = {
        "issue": 558,
        "baseline": str(BASE.relative_to(ROOT)),
        "candidate": str(NEW.relative_to(ROOT)),
        "baseline_commit": commit,
        "baseline_files": base,
        "candidate_files": new,
        "added_vs_baseline": added,
        "removed_vs_baseline": removed,
        "changed_vs_baseline": changed,
        "mechanism_source": "results/research/issue550/build_target.py (deterministic target builder)",
        "frozen_inputs": {
            "train.parquet": "813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790",
            "undirected.npz": "21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b",
            "item_ids.npy": "d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d",
            "metadata.json": "7b6ccc7f6d78498aad8a269cddfd0b47bcd3467ffd9b211167c4352012c08fa2",
            "issue550 target": "287502766fc879bcc6c5715c9a92f6cc6b9e214df7d6918483f5f9488b648d57",
        },
    }
    (ROOT / "results/research/issue558/PROVENANCE.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"added": added, "changed": changed, "removed": removed,
                      "baseline_commit": commit}, indent=1))


if __name__ == "__main__":
    main()
