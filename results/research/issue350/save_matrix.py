"""Issue #350: materialise the neighbour multi-hot matrix that is the arm's declared input."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "nbr_matrix.npy"
sys.path.insert(0, str(REPO / "stage2_RQ-VAE/TIGER_2018_nbrvec_rq"))
import nbrvec  # noqa: E402

m = nbrvec.load_matrix(REPO)
assert m.shape == (9922, 9922) and m.dtype == np.float32
np.save(OUT, m)
print(OUT, OUT.stat().st_size)
