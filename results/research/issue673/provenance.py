from __future__ import annotations
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(".").resolve()
BASE = ROOT / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq"
CAND = ROOT / "stage2_RQ-VAE/TIGER_2018_graphm3_simplicialcurv_rq"
OUT = ROOT / "results/research/issue673/PROVENANCE.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def files(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(ROOT)): sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts
        and "logs" not in p.parts and p.name != "target_identity.json"
    }


base_files, cand_files = files(BASE), files(CAND)
base_prefix = str(BASE.relative_to(ROOT)) + "/"
cand_prefix = str(CAND.relative_to(ROOT)) + "/"
base_rel = {p[len(base_prefix):]: h for p, h in base_files.items()}
cand_rel = {p[len(cand_prefix):]: h for p, h in cand_files.items()}
model_equal = all(base_rel.get(n) == cand_rel.get(n)
                  for n in ("model/__init__.py", "model/layers.py", "model/model.py", "model/utils.py"))
payload = {
    "schema": "genrec.issue673.provenance/1",
    "issue": 673,
    "baseline": {
        "path": str(BASE.relative_to(ROOT)),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "files": base_files,
    },
    "candidate": {
        "path": str(CAND.relative_to(ROOT)),
        "files": cand_files,
        "model_byte_identical": model_equal,
        "added_files": sorted(set(cand_rel) - set(base_rel)),
    },
    "mechanism": {
        "module": "simplicial_m3.py",
        "target": {
            "path": "results/research/issue673/graphm3_simplicialcurv_coords.npz",
            "sha256": sha256(ROOT / "results/research/issue673/graphm3_simplicialcurv_coords.npz"),
        },
        "identity": {
            "path": "results/research/issue673/graphm3_simplicialcurv_identity.json",
            "sha256": sha256(ROOT / "results/research/issue673/graphm3_simplicialcurv_identity.json"),
        },
    },
    "inputs": {
        "undirected": {
            "path": "assets/behavior_graph_2018/undirected.npz",
            "sha256": sha256(ROOT / "assets/behavior_graph_2018/undirected.npz"),
        },
        "item_ids": {
            "path": "assets/behavior_graph_2018/item_ids.npy",
            "sha256": sha256(ROOT / "assets/behavior_graph_2018/item_ids.npy"),
        },
        "train": {
            "path": "results/stage0_build_parquet_2018/train.parquet",
            "sha256": sha256(ROOT / "results/stage0_build_parquet_2018/train.parquet"),
        },
        "embeddings": {
            "path": "stage1_GeneEmbedding/output_2018/sentence_t5.npy",
            "sha256": sha256(ROOT / "stage1_GeneEmbedding/output_2018/sentence_t5.npy"),
        },
    },
}
OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"out": str(OUT), "model_byte_identical": model_equal,
                  "added": payload["candidate"]["added_files"],
                  "target_sha256": payload["mechanism"]["target"]["sha256"]}, indent=2))
