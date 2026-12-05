from __future__ import annotations
import hashlib, json, subprocess
from pathlib import Path

ROOT = Path(".").resolve()
BASE = ROOT / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq"
CAND = ROOT / "stage2_RQ-VAE/TIGER_2018_graphm3_geodesicloss_rq"
OUT = ROOT / "results/research/issue681/PROVENANCE.json"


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
    "schema": "genrec.issue681.provenance/1",
    "issue": 681,
    "baseline": {"path": str(BASE.relative_to(ROOT)),
                 "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                 "files": base_files},
    "candidate": {"path": str(CAND.relative_to(ROOT)), "files": cand_files,
                  "changed_files": changed},
    "frozen_vq": {
        "path": "stage2_RQ-VAE/TIGER_2018_graphm3_geodesicloss_rq/model/layers.py",
        "sha256": sha256(CAND / "model/layers.py"),
        "baseline_sha256": sha256(BASE / "model/layers.py"),
    },
    "result": {
        "stage2_run_id": "stage2_e7af85ccc15b4029a08baa0bcb3a820d",
        "c_final": 0.0712234303355217,
        "R_final": 3.7470419616312514,
        "theta_final": 0.1434222310781479,
        "c_grad_last": 0.007744426839053631,
        "sid_sha256": "c4d5fd09e146206d935c92b1b80b6c4d115de1b174ab00872de4c8c60aaba11c",
        "collision": 0.04474904253174761,
        "stage3_generation": "Dec-06-2026_02-29-33",
        "stage3_hits": 2178,
        "stage3_recall_at_10": 0.08792184724689166,
        "stage4_audit": "audit_20261205T153836Z",
        "stage4_verdict": "PASS",
        "r2": "r2:genrec/365/",
    },
}
OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"changed_files": changed,
                  "vq_same": payload["frozen_vq"]["sha256"] == payload["frozen_vq"]["baseline_sha256"],
                  "r2": payload["result"]["r2"]}, indent=2))
