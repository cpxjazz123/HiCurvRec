"""Provenance for issue #820: copy manifest, mechanism diff, model zero-diff, frozen inputs."""
import difflib
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "tools/research/stage2/contract.py").is_file())
SOURCE = ROOT / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq"
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v20_rq"
FFL_ORIGIN = ROOT / "stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v18_rq"
RECIP = ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v18_rq"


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
        ["git", "diff", "--quiet", head, "--", str(SOURCE.relative_to(ROOT))],
        cwd=ROOT).returncode == 0
    sys.path.insert(0, str(TREE))
    import geokernel_v20_ffl as K  # noqa: E402
    import graphffl as GF  # noqa: E402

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
                                                      tofile=f"v18/{rel}", n=3))

    model_zero = all((TREE / "model" / name).read_bytes() == (SOURCE / "model" / name).read_bytes()
                     for name in ("__init__.py", "layers.py", "model.py", "utils.py"))
    calibration = K.load_calibration()
    identity = K.load_identity()
    frozen = {
        "train": {"path": "results/stage0_build_parquet_2018/train.parquet",
                  "sha256": sha(ROOT / "results/stage0_build_parquet_2018/train.parquet"),
                  "contract": GF.TRAIN_SHA256},
        "items": {"path": "assets/behavior_graph_2018/item_ids.npy",
                  "sha256": sha(ROOT / "assets/behavior_graph_2018/item_ids.npy"),
                  "contract": GF.ITEMS_SHA256},
        "metadata": {"path": "assets/behavior_graph_2018/metadata.json",
                     "sha256": sha(ROOT / "assets/behavior_graph_2018/metadata.json"),
                     "contract": GF.METADATA_SHA256},
        "forward": {"path": "assets/behavior_graph_2018/forward.npz",
                    "sha256": sha(ROOT / "assets/behavior_graph_2018/forward.npz"),
                    "contract": GF.FORWARD_SHA256},
        "calibration": {"path": "results/research/issue600/motif_ffl_curvdiff_coords.npz",
                        "sha256": calibration["sha256"],
                        "content_digest": calibration["content_digest"]},
        "target": {"path": identity["target_path"], "sha256": identity["target_sha256"],
                   "content_digest": identity["target_digest"]},
    }
    for key, row in frozen.items():
        if "contract" in row:
            row["match"] = row["sha256"] == row["contract"]

    added_origin = {}
    for name, origin_dir in (("curvdiff_ffl.py", FFL_ORIGIN),
                             ("tests/test_stable_svd.py", RECIP)):
        added_origin[name] = {
            "candidate_sha256": sha(TREE / name),
            "origin_sha256": sha(origin_dir / name) if (origin_dir / name).is_file() else None,
            "origin": f"{origin_dir.relative_to(ROOT)}/{name}",
        }
    for name in ("geokernel_v20_ffl.py", "tests/test_geokernel_v20_ffl.py"):
        added_origin[name] = {"candidate_sha256": sha(TREE / name),
                              "origin_sha256": None, "origin": "new for issue 826"}

    sidecar = json.loads((TREE / "target_identity.json").read_text())
    report = {
        "schema": "genrec.issue826.provenance/1",
        "issue": 826,
        "arm": "TIGER_2018_graphffl_geokernel_v20_rq",
        "head_sha": head,
        "baseline_head_sha": head,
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
        "gain": float(calibration["gain"]),
        "directed": bool(identity["directed"]),
        "asymmetric_edges": int(identity["asymmetric_edges"]),
        "norm_weight_effective": identity["norm_weight_effective"],
        "asymmetry": identity["asymmetry"],
    }
    (ROOT / "results/research/issue826/PROVENANCE.json").write_text(
        json.dumps(report, indent=2) + "\n")
    print(json.dumps({"head_sha": head, "source_matches_baseline": source_matches_baseline,
                      "identical": len(files) - len(modified) - len(missing),
                      "modified": modified, "missing": missing, "added": added,
                      "model_zero_diff": model_zero,
                      "target_sha256": identity["target_sha256"],
                      "asymmetry": identity["asymmetry"],
                      "norm_weight_effective": identity["norm_weight_effective"],
                      "asymmetric_edges": identity["asymmetric_edges"]}, indent=2))


if __name__ == "__main__":
    main()
