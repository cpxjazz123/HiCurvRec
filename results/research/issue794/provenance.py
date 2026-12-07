"""Issue #787 provenance: copy manifest, model diff, mechanism diff, frozen input hashes."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "tools/research/stage2/contract.py").is_file())
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v12_rq"
SOURCE = ROOT / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq"
sys.path.insert(0, str(TREE))
import geokernel_v12_m3 as K  # noqa: E402


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def files(base: Path):
    out = {}
    for path in sorted(base.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or ".pytest_cache" in path.parts:
            continue
        if path.suffix == ".pyc":
            continue
        out[str(path.relative_to(base))] = sha(path)
    return out


def main() -> None:
    candidate = files(TREE)
    source = files(SOURCE)
    model_diff = []
    for rel in ("model/__init__.py", "model/layers.py", "model/model.py", "model/utils.py"):
        if (TREE / rel).read_bytes() != (SOURCE / rel).read_bytes():
            model_diff.append(rel)
    identity = json.loads(ROOT.joinpath(*K.IDENTITY_REL).read_text())
    added = sorted(set(candidate) - set(source))
    removed = sorted(set(source) - set(candidate))
    changed = sorted(k for k in set(candidate) & set(source) if candidate[k] != source[k])
    payload = {
        "schema": "genrec.issue794.provenance/1",
        "issue": 794,
        "baseline_sha": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "source_tree": str(SOURCE.relative_to(ROOT)),
        "candidate_tree": str(TREE.relative_to(ROOT)),
        "model_diff_vs_copy_source": model_diff,
        "model_files_byte_identical": not model_diff,
        "mechanism_diff": {"added": added, "removed": removed, "changed": changed},
        "source_files": source,
        "candidate_files": candidate,
        "kernel_sha256": candidate["geokernel_v12_m3.py"],
        "graphcoord_sha256": candidate["graphcoord.py"],
        "zero_diag_sha256": candidate["zero_diag.py"],
        "curvdiff_m3_sha256": candidate["curvdiff_m3.py"],
        "calibration": {
            "coordinates": {
                "path": "results/research/issue572/motif_tri_curvdiff2_coords.npz",
                "sha256": sha(ROOT / "results/research/issue572/motif_tri_curvdiff2_coords.npz"),
            },
            "stats": {
                "path": "results/research/issue572/curvdiff_m3_stats.json",
                "sha256": sha(ROOT / "results/research/issue572/curvdiff_m3_stats.json"),
            },
            "curvatures": identity["curvatures"],
            "sigmas": identity["sigmas"],
            "gain": identity["gain"],
            "curvature_gain": identity["curvature_gain"],
            "curvature_reference_norm": identity["curvature_reference_norm"],
        },
        "mechanism_constants": {
            "abs_weight": K.ABS_WEIGHT, "norm_weight": K.NORM_WEIGHT, "local_weight": K.LOCAL_WEIGHT,
            "decay_cap": K.DECAY_CAP, "asymmetry_ref": K.ASYMMETRY_REF,
            "affine_intercept": K.AFFINE_INTERCEPT, "affine_slope": K.AFFINE_SLOPE,
            "envelope_lo": K.ENVELOPE_LO, "envelope_hi": K.ENVELOPE_HI,
            "curvature_reference_norm": K.CURVATURE_REFERENCE_NORM,
            "lookup_table": None, "refit": False,
        },
        "frozen_inputs": {
            "graph_sha256": identity["graph_sha256"],
            "train_sha256": identity["train_sha256"],
            "items_sha256": identity["items_sha256"],
            "metadata_sha256": identity["metadata_sha256"],
        },
        "target": {
            "path": str(Path(identity["target_path"]).relative_to(ROOT)),
            "sha256": identity["target_sha256"],
            "content_digest": identity["target_digest"],
            "valid": int(np.asarray(np.load(identity["target_path"])["valid"], dtype=bool).sum()),
            "kernel_min": identity["kernel_min"],
            "kernel_max": identity["kernel_max"],
            "kernel_mean": identity["kernel_mean"],
            "enhanced_share": identity["enhanced_share"],
            "damped_share": identity["damped_share"],
        },
    }
    out = ROOT / "results/research/issue794/PROVENANCE.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in (
        "baseline_sha", "model_files_byte_identical", "mechanism_diff",
        "kernel_sha256", "graphcoord_sha256", "mechanism_constants", "target")}, indent=2))


if __name__ == "__main__":
    main()
