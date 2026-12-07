"""Provenance for issue #810: copy manifest, mechanism diff, model zero-diff, frozen inputs."""
import difflib
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "tools/research/stage2/contract.py").is_file())
SOURCE = ROOT / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq"
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v17_rq"
V16 = ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v16_rq"
BASELINE_HEAD_SHA = "b98f454123ed49d7d6b109a1fb7739b9afdf80dc"


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel_files(base: Path):
    out = []
    for path in sorted(base.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        out.append(path.relative_to(base))
    return out


def main() -> None:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    source_matches_baseline = subprocess.run(
        ["git", "diff", "--quiet", BASELINE_HEAD_SHA, "--", str(SOURCE.relative_to(ROOT))],
        cwd=ROOT).returncode == 0
    sys.path.insert(0, str(TREE))
    import graphcoord as GC  # noqa: E402
    import graphrecip as GR  # noqa: E402
    import geokernel_v17_recip as K  # noqa: E402

    files = []
    for rel in rel_files(SOURCE):
        src = SOURCE / rel
        dst = TREE / rel
        files.append({"path": rel.as_posix(), "source_sha256": sha(src),
                      "copy_sha256": sha(dst) if dst.is_file() else None,
                      "status": "identical" if dst.is_file() and sha(dst) == sha(src)
                      else ("modified" if dst.is_file() else "missing")})
    sourceset = {r.as_posix() for r in rel_files(SOURCE)}
    added = [r.as_posix() for r in rel_files(TREE) if r.as_posix() not in sourceset]
    modified = [f["path"] for f in files if f["status"] != "identical"]
    missing = [f["path"] for f in files if f["status"] == "missing"]

    diff_text = {}
    for rel in modified:
        a = (SOURCE / rel).read_text().splitlines(keepends=True)
        b = (TREE / rel).read_text().splitlines(keepends=True)
        diff_text[rel] = "".join(difflib.unified_diff(a, b, fromfile=f"source/{rel}",
                                                      tofile=f"v17/{rel}", n=3))

    model_zero = all((TREE / "model" / name).read_bytes() == (SOURCE / "model" / name).read_bytes()
                     for name in ("__init__.py", "layers.py", "model.py", "utils.py"))
    calibration = K.load_calibration()
    identity = K.load_identity()
    frozen = {
        "train": {"path": "results/stage0_build_parquet_2018/train.parquet",
                  "sha256": sha(ROOT / "results/stage0_build_parquet_2018/train.parquet"),
                  "contract": GR.TRAIN_SHA256},
        "items": {"path": "assets/behavior_graph_2018/item_ids.npy",
                  "sha256": sha(ROOT / "assets/behavior_graph_2018/item_ids.npy"),
                  "contract": GR.ITEMS_SHA256},
        "metadata": {"path": "assets/behavior_graph_2018/metadata.json",
                     "sha256": sha(ROOT / "assets/behavior_graph_2018/metadata.json"),
                     "contract": GR.METADATA_SHA256},
        "forward": {"path": "assets/behavior_graph_2018/forward.npz",
                    "sha256": sha(ROOT / "assets/behavior_graph_2018/forward.npz"),
                    "contract": GR.FORWARD_SHA256},
        "calibration": {"path": "results/research/issue729/motif_recip_mixed_coords.npz",
                        "sha256": calibration["sha256"],
                        "content_digest": calibration["content_digest"]},
        "target": {"path": identity["target_path"], "sha256": identity["target_sha256"],
                   "content_digest": identity["target_digest"]},
    }
    for key, row in frozen.items():
        if "contract" in row:
            row["match"] = row["sha256"] == row["contract"]

    added_origin = {}
    for name in ("curvdiff_mixed.py", "zero_diag.py", "geokernel_v17_recip.py",
                 "tests/test_stable_svd.py", "tests/test_geokernel_v17_recip.py"):
        added_origin[name] = {
            "candidate_sha256": sha(TREE / name),
            "origin_sha256": (sha(V16 / name) if (V16 / name).is_file() else
                              sha(V16 / name.replace("v17", "v16")) if "v17" in name else None),
            "origin": f"stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v16_rq/{name}"
                      if (V16 / name).is_file() else
                      f"stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v16_rq/{name.replace('v17', 'v16')}",
        }

    sidecar = json.loads((TREE / "target_identity.json").read_text())
    report = {
        "schema": "genrec.issue810.provenance/1",
        "issue": 810,
        "arm": "TIGER_2018_graphrecip_geokernel_v17_rq",
        "head_sha": head,
        "baseline_head_sha": BASELINE_HEAD_SHA,
        "source_matches_baseline": source_matches_baseline,
        "copy_source": {"path": str(SOURCE.relative_to(ROOT)), "files": files},
        "summary": {"source_files": len(files), "identical": len(files) - len(modified) - len(missing),
                    "modified": modified, "missing": missing, "added": added},
        "mechanism_diff": diff_text,
        "model_byte_identical": model_zero,
        "frozen_inputs": frozen,
        "target_identity": {
            "schema": sidecar["schema"],
            "keys": sorted(sidecar.keys()),
            "path": sidecar["path"],
            "sha256": sidecar["sha256"],
            "content_digest": sidecar["content_digest"],
            "uses_documented_keys": all(k in sidecar for k in
                                        ("path", "sha256", "content_digest")),
        },
        "added_file_origin": added_origin,
        "calibration_sha256": calibration["sha256"],
        "curvatures": np.asarray(calibration["curvatures"], dtype=float).tolist(),
        "asymmetry": identity["asymmetry"],
        "norm_weight_effective": identity["norm_weight_effective"],
    }
    (ROOT / "results/research/issue810/PROVENANCE.json").write_text(
        json.dumps(report, indent=2) + "\n")
    print(json.dumps({"head_sha": head, "baseline_head_sha": BASELINE_HEAD_SHA,
                      "source_matches_baseline": source_matches_baseline,
                      "identical": len(files) - len(modified) - len(missing),
                      "modified": modified, "missing": missing, "added": added,
                      "model_zero_diff": model_zero,
                      "target_sha256": identity["target_sha256"],
                      "asymmetry": identity["asymmetry"],
                      "norm_weight_effective": identity["norm_weight_effective"]}, indent=2))


if __name__ == "__main__":
    main()
