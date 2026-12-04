"""The evaluation formulas of `analysis_sid_recall/graphlet_contract.py`, as torch.

The tree cannot import a module from outside `stage2_RQ-VAE/`: the launcher copies the candidate
into an immutable run directory (`tools/research/stage2/contract.py`). These are the same
formulas, transcribed once, so the training-side tests and the scorer compare like with like;
`tests/test_layered_graphlet.py::test_c11_forward_matches_the_independent_scorer` additionally
checks them against the real scorer at the repository root when that file is reachable.
"""
from __future__ import annotations

import numpy as np

CODES = 3


def shared_prefix(tokens: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    sliced = np.asarray(tokens)[:, :CODES]
    equal = sliced[u] == sliced[v]
    return np.cumprod(equal, axis=1).sum(axis=1).astype(np.float64)


def delta_of(kind: str, s_ab, s_bc, s_ac):
    if kind == "chain":
        return (s_ab + s_bc) / 2.0 - s_ac
    if kind in ("fork", "merge"):
        return s_bc - (s_ab + s_ac) / 2.0
    raise ValueError(f"unknown kind: {kind}")
