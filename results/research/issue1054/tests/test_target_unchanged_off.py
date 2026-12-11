"""Issue #1054: OFF target is the frozen Phase 1 target bitwise; SHA unchanged."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
ROOT = HERE.parents[4]
TREE = ROOT / "stage2_RQ-VAE/_archive/TIGER_2018_graphm3_geokernel_phase3_sametarget_rq"
sys.path.insert(0, str(TREE))
import gate  # noqa: E402

PHASE1 = {
    "wedge": ROOT / "results/research/issue501/motif_wedge_coords.npz",
    "m4": ROOT / "results/research/issue495/motif_sq_coords.npz",
    "m3": ROOT / "results/research/issue488/motif_tri_coords.npz",
    "recip": ROOT / "results/research/issue956/graphrecip_k64_base_coords.npz",
    "ffl": ROOT / "results/research/issue498/motif_ffl_coords.npz",
}
PHASE3_G0 = {
    "wedge": ROOT / "results/research/issue1016/wedge_sametarget_coords.npz",
    "m4": ROOT / "results/research/issue1016/m4_sametarget_coords.npz",
    "m3": ROOT / "results/research/issue1016/m3_sametarget_coords.npz",
    "recip": ROOT / "results/research/issue1016/recip_sametarget_coords.npz",
    "ffl": ROOT / "results/research/issue1016/ffl_sametarget_coords.npz",
}
EXPECTED_SHA = {
    "wedge": "2b11bac6204666ea1356b1cff62a7b728e239d2757cf521fd3c20bcda6d50c32",
    "m4": "adda84ae5a0f52efb3d79d4c8c55a54e70e4a587d4bd98b6be14ac382834d007",
    "m3": "25cc820cd78e42cf8bedb408d5f6ffae6a440909a0653927a18f1c93e19c5ca1",
    "recip": "e0bb9189e6db2dfa755770a63efec0e61ee915ad0f1a6cf2cc0b015994cf6f23",
    "ffl": "35653c7341109bd0fd29c92e6aa0483aa3bc2d81631f216a6ea415b93bfa8126",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_off_target_bitwise_and_sha_unchanged():
    for motif, path in PHASE1.items():
        assert _sha256(path) == EXPECTED_SHA[motif], motif
        with np.load(path, allow_pickle=False) as data:
            reference = {key: np.asarray(data[key]) for key in data.files}
        off = gate.off_target(path)
        assert set(off) == set(reference), motif
        for key in reference:
            assert np.array_equal(off[key], reference[key]), (motif, key)
        assert np.asarray(off["content_digest"]).item() == np.asarray(
            reference["content_digest"]
        ).item(), motif


def test_phase3_g0_targets_are_bitwise_phase1():
    for motif, phase1 in PHASE1.items():
        phase3 = PHASE3_G0[motif]
        assert _sha256(phase1) == _sha256(phase3), motif
        with np.load(phase1, allow_pickle=False) as left, np.load(
            phase3, allow_pickle=False
        ) as right:
            assert set(left.files) == set(right.files), motif
            for key in left.files:
                assert np.array_equal(np.asarray(left[key]), np.asarray(right[key])), (
                    motif,
                    key,
                )
