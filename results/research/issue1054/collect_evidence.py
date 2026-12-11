"""Issue #1054 evidence collector: shared-file SHAs, model 20/20, target SHAs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
TREES = {
    "wedge": ROOT / "stage2_RQ-VAE/_archive/TIGER_2018_graphwedge_geokernel_phase3_sametarget_rq",
    "m4": ROOT / "stage2_RQ-VAE/_archive/TIGER_2018_graphm4_geokernel_phase3_sametarget_rq",
    "m3": ROOT / "stage2_RQ-VAE/_archive/TIGER_2018_graphm3_geokernel_phase3_sametarget_rq",
    "recip": ROOT / "stage2_RQ-VAE/_archive/TIGER_2018_graphrecip_geokernel_phase3_sametarget_rq",
    "ffl": ROOT / "stage2_RQ-VAE/_archive/TIGER_2018_graphffl_geokernel_phase3_sametarget_rq",
}
PHASE1_SOURCES = {
    "wedge": ROOT / "stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphwedge_singlecard_calib_rq",
    "m4": ROOT / "stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphm4_singlecard_calib_rq",
    "m3": ROOT / "stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphm3_singlecard_calib_rq",
    "recip": ROOT / "stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq",
    "ffl": ROOT / "stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphffl_singlecard_calib_rq",
}
PHASE1_TARGETS = {
    "wedge": ROOT / "results/research/issue501/motif_wedge_coords.npz",
    "m4": ROOT / "results/research/issue495/motif_sq_coords.npz",
    "m3": ROOT / "results/research/issue488/motif_tri_coords.npz",
    "recip": ROOT / "results/research/issue956/graphrecip_k64_base_coords.npz",
    "ffl": ROOT / "results/research/issue498/motif_ffl_coords.npz",
}
PHASE3_TARGETS = {
    "wedge": ROOT / "results/research/issue1016/wedge_sametarget_coords.npz",
    "m4": ROOT / "results/research/issue1016/m4_sametarget_coords.npz",
    "m3": ROOT / "results/research/issue1016/m3_sametarget_coords.npz",
    "recip": ROOT / "results/research/issue1016/recip_sametarget_coords.npz",
    "ffl": ROOT / "results/research/issue1016/ffl_sametarget_coords.npz",
}
FILES = ("__init__.py", "layers.py", "model.py", "utils.py")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    shared = {}
    for name in ("gate.py", "gated_target.py", "probe_harness.py"):
        hashes = {motif: sha256(tree / name) for motif, tree in TREES.items()}
        shared[name] = {
            "hashes": hashes,
            "identical": len(set(hashes.values())) == 1,
            "sha256": next(iter(hashes.values())),
        }
    (OUT / "artifact_sha256.json").write_text(
        json.dumps({
            "schema": "genrec.issue1054.artifact_sha256/1",
            "shared": shared,
            "trainers": {motif: sha256(tree / "train_rqvae.py") for motif, tree in TREES.items()},
        }, indent=2) + "\n",
        encoding="utf-8",
    )

    model = {"schema": "genrec.issue1054.model_zero_diff/1", "total": 0, "identical": 0, "pairs": {}}
    for motif, tree in TREES.items():
        source = PHASE1_SOURCES[motif]
        record = {}
        for name in FILES:
            left = source / "model" / name
            right = tree / "model" / name
            same = sha256(left) == sha256(right)
            record[name] = {
                "phase1_sha256": sha256(left),
                "phase3_sha256": sha256(right),
                "identical": same,
            }
            model["total"] += 1
            model["identical"] += int(same)
        model["pairs"][motif] = {
            "phase1": str(source),
            "phase3": str(tree),
            "files": record,
        }
    model["all_identical"] = model["total"] == model["identical"]
    (OUT / "model_zero_diff.json").write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")

    targets = {"schema": "genrec.issue1054.target_sha/1", "motifs": {}}
    for motif in TREES:
        phase1 = PHASE1_TARGETS[motif]
        phase3 = PHASE3_TARGETS[motif]
        payload = {
            "phase1": str(phase1),
            "phase1_sha256": sha256(phase1),
            "phase3_g0": str(phase3),
            "phase3_g0_sha256": sha256(phase3),
            "bitwise_sha_equal": sha256(phase1) == sha256(phase3),
        }
        with np.load(phase1, allow_pickle=False) as left, np.load(
            phase3, allow_pickle=False
        ) as right:
            payload["all_arrays_equal"] = all(
                np.array_equal(np.asarray(left[key]), np.asarray(right[key]))
                for key in left.files
            )
        targets["motifs"][motif] = payload
    targets["all_equal"] = all(
        value["bitwise_sha_equal"] and value["all_arrays_equal"]
        for value in targets["motifs"].values()
    )
    (OUT / "target_sha.json").write_text(json.dumps(targets, indent=2) + "\n", encoding="utf-8")
    print("wrote artifact_sha256.json, model_zero_diff.json, target_sha.json")


if __name__ == "__main__":
    main()
