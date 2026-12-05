from __future__ import annotations
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(".").resolve()
BASE = ROOT / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq"
CAND = ROOT / "stage2_RQ-VAE/TIGER_2018_graphffl_overlapdamp_v2_rq"
OUT = ROOT / "results/research/issue665/PROVENANCE.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def files(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(ROOT)): sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
        and "__pycache__" not in path.parts
        and ".pytest_cache" not in path.parts
        and "logs" not in path.parts
        and path.name != "target_identity.json"
    }


base_files = files(BASE)
cand_files = files(CAND)
base_prefix = str(BASE.relative_to(ROOT)) + "/"
cand_prefix = str(CAND.relative_to(ROOT)) + "/"
base_rel = {p[len(base_prefix):]: h for p, h in base_files.items()}
cand_rel = {p[len(cand_prefix):]: h for p, h in cand_files.items()}
model_equal = all(base_rel.get(name) == cand_rel.get(name)
                  for name in ("model/__init__.py", "model/layers.py", "model/model.py", "model/utils.py"))
payload = {
    "schema": "genrec.issue665.provenance/1",
    "issue": 665,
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
        "curvdiff": "curvdiff_ffl.py",
        "kernel": "riccikernel_ffl.py",
        "diff_vs_m4": "motif import + FFL calibration + FFL target hash binding only",
        "calibration": {
            "path": "results/research/issue600/motif_ffl_curvdiff_coords.npz",
            "sha256": sha256(ROOT / "results/research/issue600/motif_ffl_curvdiff_coords.npz"),
        },
        "calibration_stats": {
            "path": "results/research/issue600/curvdiff_stats_ffl.json",
            "sha256": sha256(ROOT / "results/research/issue600/curvdiff_stats_ffl.json"),
        },
        "target": {
            "path": "results/research/issue665/graphffl_overlapdamp_v2_coords.npz",
            "sha256": sha256(ROOT / "results/research/issue665/graphffl_overlapdamp_v2_coords.npz"),
        },
    },
    "inputs": {
        "forward": {
            "path": "assets/behavior_graph_2018/forward.npz",
            "sha256": sha256(ROOT / "assets/behavior_graph_2018/forward.npz"),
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
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps({
    "out": str(OUT),
    "model_byte_identical": model_equal,
    "added_files": payload["candidate"]["added_files"],
    "target_sha256": payload["mechanism"]["target"]["sha256"],
}, indent=2))
