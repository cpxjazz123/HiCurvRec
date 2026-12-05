from __future__ import annotations
import hashlib, json, subprocess
from pathlib import Path

ROOT = Path(".").resolve()
BASE = ROOT / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq"
CAND = ROOT / "stage2_RQ-VAE/TIGER_2018_graphffl_directedcurv_rq"
OUT = ROOT / "results/research/issue683/PROVENANCE.json"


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
    "schema": "genrec.issue683.provenance/1",
    "issue": 683,
    "baseline": {"path": str(BASE.relative_to(ROOT)),
                 "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                 "files": base_files},
    "candidate": {"path": str(CAND.relative_to(ROOT)), "files": cand_files,
                  "changed_files": changed},
    "frozen": {
        "layers": {"candidate": sha256(CAND / "model/layers.py"),
                   "baseline": sha256(BASE / "model/layers.py")},
        "graphffl": {"candidate": sha256(CAND / "graphffl.py"),
                     "baseline": sha256(BASE / "graphffl.py")},
    },
    "result": {
        "stage2_run_id": "stage2_8f3c04fb093b4a44b32d3067f80695d3",
        "alpha_final": 0.5908373991648356,
        "c_final": 0.09468600402275722,
        "alpha_grad": 0.0019311378321920831,
        "c_grad": 7.971590558023915e-08,
        "sid_sha256": "e1f6719b90ff4d6c6b96395614f6f1d80448187f2e752209b60e1d5fbae5f397",
        "collision": 0.08899415440435399,
        "stage3_generation": "Dec-06-2026_03-18-51",
        "stage3_hits": 2321,
        "stage3_recall_at_10": 0.09369449378330373,
        "stage4_audit": "audit_20261205T162817Z",
        "stage4_verdict": "PASS",
        "r2": "r2:genrec/366/",
    },
}
OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"changed_files": changed,
                  "layers_same": payload["frozen"]["layers"]["candidate"] == payload["frozen"]["layers"]["baseline"],
                  "graphffl_same": payload["frozen"]["graphffl"]["candidate"] == payload["frozen"]["graphffl"]["baseline"],
                  "r2": payload["result"]["r2"]}, indent=2))
