from __future__ import annotations
import hashlib, json, subprocess
from pathlib import Path

ROOT = Path(".").resolve()
BASE = ROOT / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq"
CAND = ROOT / "stage2_RQ-VAE/TIGER_2018_graphffl_bispectral_rq"
OUT = ROOT / "results/research/issue685/PROVENANCE.json"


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
    "schema": "genrec.issue685.provenance/1",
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
        "stage2_run_id": "stage2_2e72be5bf45249cc8195e48c1fb1cdd7",
        "alpha_final": 0.5907536546389262,
        "c_out_final": 0.024593178182840347,
        "c_in_final": -0.0013964197132736444,
        "alpha_grad": 0.001900692315151294,
        "c_out_grad": 3.708421586941698e-08,
        "c_in_grad": 5.476099203723569e-10,
        "sid_sha256": "43dc7a1b859f5fa0964607d66e1832407d6426d7dfb666eeab07fd84f3c22376",
        "collision": 0.08627292884499094,
        "stage3_generation": "Dec-06-2026_03-44-53",
        "stage3_hits": 2264,
        "stage3_recall_at_10": 0.09139350880025836,
        "stage4_audit": "audit_20261205T165414Z",
        "stage4_verdict": "PASS",
        "r2": "r2:genrec/367/",
    },
}
OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"changed_files": changed,
                  "layers_same": payload["frozen"]["layers"]["candidate"] == payload["frozen"]["layers"]["baseline"],
                  "graphffl_same": payload["frozen"]["graphffl"]["candidate"] == payload["frozen"]["graphffl"]["baseline"],
                  "r2": payload["result"]["r2"]}, indent=2))
