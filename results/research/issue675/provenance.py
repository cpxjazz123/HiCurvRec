from __future__ import annotations
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(".").resolve()
BASE = ROOT / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq"
CAND = ROOT / "stage2_RQ-VAE/TIGER_2018_graphm3_sphericalquant_rq"
OUT = ROOT / "results/research/issue675/PROVENANCE.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def files(root: Path) -> dict[str, str]:
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted(root.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts
            and "logs" not in p.parts and p.name != "target_identity.json"}


base_files, cand_files = files(BASE), files(CAND)
base_prefix = str(BASE.relative_to(ROOT)) + "/"
cand_prefix = str(CAND.relative_to(ROOT)) + "/"
base_rel = {p[len(base_prefix):]: h for p, h in base_files.items()}
cand_rel = {p[len(cand_prefix):]: h for p, h in cand_files.items()}
changed = sorted(k for k in set(base_rel) | set(cand_rel) if base_rel.get(k) != cand_rel.get(k))
payload = {
    "schema": "genrec.issue675.provenance/1",
    "issue": 675,
    "baseline": {"path": str(BASE.relative_to(ROOT)),
                 "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                 "files": base_files},
    "candidate": {"path": str(CAND.relative_to(ROOT)), "files": cand_files,
                  "changed_files": changed},
    "mechanism": {
        "module": "model/spherical.py",
        "layers": "model/layers.py",
        "curvature": {
            "path": "results/research/issue675/spherical_curvature.json",
            "sha256": sha256(ROOT / "results/research/issue675/spherical_curvature.json"),
        },
        "target": {
            "path": "results/research/issue488/motif_tri_coords.npz",
            "sha256": sha256(ROOT / "results/research/issue488/motif_tri_coords.npz"),
            "note": "frozen m3 target unchanged",
        },
    },
}
OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"changed_files": changed,
                  "curvature_sha256": payload["mechanism"]["curvature"]["sha256"]}, indent=2))
