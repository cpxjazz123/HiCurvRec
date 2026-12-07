"""Issue #897: copy manifest, mechanism diff and frozen-input registration."""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SOURCE_REL = "stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq"
DEST_REL = "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v27_rq"
FROZEN_INPUTS = [
    "assets/behavior_graph_2018/undirected.npz",
    "assets/behavior_graph_2018/item_ids.npy",
    "assets/behavior_graph_2018/metadata.json",
    "results/stage0_build_parquet_2018/train.parquet",
    "results/research/issue572/motif_wedge_curvdiff_coords.npz",
    "results/research/issue572/curvdiff_stats.json",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def files_under(root: Path) -> list[str]:
    out = []
    for path in root.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
            out.append(str(path.relative_to(root)))
    return sorted(out)


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def main() -> int:
    source, dest = REPO / SOURCE_REL, REPO / DEST_REL
    source_files = files_under(source)
    dest_files = files_under(dest)
    rows = []
    for rel in source_files:
        s, d = source / rel, dest / rel
        rows.append({"path": rel, "source_sha256": sha256(s), "source_bytes": s.stat().st_size,
                     "dest_sha256": sha256(d), "dest_bytes": d.stat().st_size,
                     "identical": s.read_bytes() == d.read_bytes()})
    modified = [r["path"] for r in rows if not r["identical"]]
    added = sorted(set(dest_files) - set(source_files))

    diff = subprocess.run(["diff", "-ruN", "--exclude=__pycache__",
                           "graphcoord/TIGER_2018_graphwedge_rq",
                           "TIGER_2018_graphwedge_geokernel_v27_rq"],
                          cwd=REPO / "stage2_RQ-VAE", capture_output=True, text=True)
    (OUT / "MECHANISM_DIFF.diff").write_text(diff.stdout, encoding="utf-8")

    model_zero = all(
        (source / "model" / name).read_bytes() == (dest / "model" / name).read_bytes()
        for name in ("__init__.py", "layers.py", "model.py", "utils.py"))

    calibration = np.load(REPO / "results/research/issue572/motif_wedge_curvdiff_coords.npz",
                          allow_pickle=False)
    stats = json.loads((REPO / "results/research/issue572/curvdiff_stats.json").read_text())
    audits = stats["audit"]["audits"]
    zero = float(audits["zero_curvature"]["raw"]["log_distortion"])
    adaptive = float(audits["adaptive"]["raw"]["log_distortion"])
    gain = max(0.0, (zero - adaptive) / zero) if zero > 0 else 0.0

    payload = {
        "schema": "genrec.issue897.copy_manifest/1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "repo_sha": git("rev-parse", "HEAD"),
        "source_commit": git("log", "-1", "--format=%H", "--", SOURCE_REL),
        "source": SOURCE_REL,
        "destination": DEST_REL,
        "files": rows,
        "counts": {"source_files": len(source_files), "identical": len(rows) - len(modified),
                   "modified": len(modified), "added": len(added)},
        "modified": modified,
        "added": added,
        "mechanism_diff": "results/research/issue897/MECHANISM_DIFF.diff",
        "model_zero_diff": model_zero,
        "frozen_inputs": {rel: {"sha256": sha256(REPO / rel), "bytes": (REPO / rel).stat().st_size}
                          for rel in FROZEN_INPUTS},
        "calibration": {
            "curvatures": calibration["curvatures"].tolist(),
            "block_scales": calibration["block_scales"].tolist(),
            "gain": gain,
            "zero_log_distortion": zero,
            "adaptive_log_distortion": adaptive,
        },
        "declared_constants": {
            "graph_sha256": "21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b",
            "train_sha256": "813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790",
            "items_sha256_graphcoord": "bec0dd070b4eb480413c84feeb7ab914ebb07ce0df6a43bfa8855aecc6143cc5",
            "items_sha256_graphwedge": "d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d",
            "metadata_sha256": "7b6ccc7f6d78498aad8a269cddfd0b47bcd3467ffd9b211167c4352012c08fa2",
        },
    }
    (OUT / "COPY_MANIFEST.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"counts": payload["counts"], "model_zero_diff": model_zero,
                      "modified": modified, "added": added, "repo_sha": payload["repo_sha"],
                      "source_commit": payload["source_commit"],
                      "frozen_inputs": {k: v["sha256"][:12] for k, v in payload["frozen_inputs"].items()},
                      "gain": gain}, indent=2))
    return 0 if model_zero else 1


if __name__ == "__main__":
    raise SystemExit(main())
