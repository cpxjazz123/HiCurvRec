"""Provenance for issue #555: graphwedge -> CurvAlignDiffRQ migration."""
from __future__ import annotations
import hashlib, json, subprocess
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
BASE = ROOT / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq"
NEW = ROOT / "stage2_RQ-VAE/TIGER_2018_graphwedge_curvalign_rq"
SOURCE = ROOT / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_curvdiff_rq/curvdiff.py"


def sha(p: Path) -> str:
    d = hashlib.sha256()
    with p.open("rb") as h:
        for b in iter(lambda: h.read(1 << 20), b""):
            d.update(b)
    return d.hexdigest()


def tree(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts}


def main():
    base, new = tree(BASE), tree(NEW)
    added = sorted(set(new) - set(base))
    removed = sorted(set(base) - set(new))
    changed = sorted(n for n in set(base) & set(new) if base[n] != new[n])
    commit = subprocess.check_output(["git", "-C", str(ROOT), "log", "-1", "--format=%H", "--",
                                      "stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq"], text=True).strip()
    # Mechanism identity: the migrated module differs from #550 only in motif/target constants.
    a = SOURCE.read_text().splitlines()
    b = (NEW / "curvdiff.py").read_text().splitlines()
    diff = [i for i in range(max(len(a), len(b)))
            if (a[i] if i < len(a) else None) != (b[i] if i < len(b) else None)]
    payload = {"issue": 555, "baseline": str(BASE.relative_to(ROOT)),
               "candidate": str(NEW.relative_to(ROOT)), "baseline_commit": commit,
               "baseline_files": base, "candidate_files": new,
               "added_vs_baseline": added, "removed_vs_baseline": removed,
               "changed_vs_baseline": changed,
               "mechanism_diff_lines_vs_550_curvdiff": diff,
               "mechanism_source": str(SOURCE.relative_to(ROOT)),
               "frozen_inputs": {
                   "train.parquet": "813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790",
                   "undirected.npz": "21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b",
                   "item_ids.npy": "d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d",
                   "metadata.json": "7b6ccc7f6d78498aad8a269cddfd0b47bcd3467ffd9b211167c4352012c08fa2",
                   "issue550 wedge target": "287502766fc879bcc6c5715c9a92f6cc6b9e214df7d6918483f5f9488b648d57"}}
    (ROOT / "results/research/issue555/PROVENANCE.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"added": added, "changed": changed, "removed": removed,
                      "baseline_commit": commit, "mechanism_diff_lines_vs_550": len(diff)}, indent=1))


if __name__ == "__main__":
    main()
