"""Issue #1054: model/*.py must remain 20/20 byte-identical to Phase 1."""
from __future__ import annotations

import hashlib
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[4]
PAIRS = {
    "wedge": (
        ROOT / "stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphwedge_singlecard_calib_rq",
        ROOT / "stage2_RQ-VAE/_archive/TIGER_2018_graphwedge_geokernel_phase3_sametarget_rq",
    ),
    "m4": (
        ROOT / "stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphm4_singlecard_calib_rq",
        ROOT / "stage2_RQ-VAE/_archive/TIGER_2018_graphm4_geokernel_phase3_sametarget_rq",
    ),
    "m3": (
        ROOT / "stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphm3_singlecard_calib_rq",
        ROOT / "stage2_RQ-VAE/_archive/TIGER_2018_graphm3_geokernel_phase3_sametarget_rq",
    ),
    "recip": (
        ROOT / "stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq",
        ROOT / "stage2_RQ-VAE/_archive/TIGER_2018_graphrecip_geokernel_phase3_sametarget_rq",
    ),
    "ffl": (
        ROOT / "stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphffl_singlecard_calib_rq",
        ROOT / "stage2_RQ-VAE/_archive/TIGER_2018_graphffl_geokernel_phase3_sametarget_rq",
    ),
}
FILES = ("__init__.py", "layers.py", "model.py", "utils.py")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_model_files_20_of_20_identical():
    identical = 0
    total = 0
    for motif, (phase1, phase3) in PAIRS.items():
        for name in FILES:
            left = phase1 / "model" / name
            right = phase3 / "model" / name
            assert left.is_file(), (motif, left)
            assert right.is_file(), (motif, right)
            assert _sha256(left) == _sha256(right), (motif, name)
            identical += 1
            total += 1
    assert (identical, total) == (20, 20)
