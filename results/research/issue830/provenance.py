"""Issue #830 provenance: hash the candidate tree, target, identity and evidence files."""
import hashlib
import json
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "tools/research/stage2/contract.py").is_file())
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v21_rq"
FILES = sorted(str(p.relative_to(ROOT)) for p in TREE.rglob("*")
               if p.is_file() and "__pycache__" not in p.parts and p.suffix in {".py", ".json"})
FILES += ["results/research/issue830/DIAGNOSIS.md", "results/research/issue830/DIAGNOSIS.json",
          "results/research/issue830/graphwedge_geokernel_v21_coords.npz",
          "results/research/issue830/graphwedge_geokernel_v21_identity.json",
          "results/research/issue830/PYTEST_FULL.log", "results/research/issue830/DDP_SMOKE.log",
          "results/research/issue830/RED_PROOF.log"]

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

records = {rel: sha(ROOT / rel) for rel in FILES}
out = {"schema": "genrec.issue830.provenance/1", "issue": 830, "files": records}
(ROOT / "results/research/issue830/PROVENANCE.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps({"files": len(records)}, indent=1))
