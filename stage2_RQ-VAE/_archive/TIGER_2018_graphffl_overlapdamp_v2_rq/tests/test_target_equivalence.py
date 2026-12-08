from __future__ import annotations
import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(TREE))
import graphffl as GF
import riccikernel_ffl as CK


def test_real_graph_beta_zero_array_equivalence():
    graph = GF.load_forward(ROOT.joinpath(*GF.FORWARD_REL))
    ids = np.asarray(np.load(ROOT.joinpath(*CK.GC.ITEMS_REL), allow_pickle=False), dtype=np.int64)
    cal = CK.load_calibration()
    a = GF.motif_matrix(graph)[0]
    kernel = CK.kernel_adjacency(
        a, np.zeros(4), cal["raw"], cal["block_scales"],
        beta_minus=0.0, beta_plus=0.0,
    )
    assert (kernel != a).nnz == 0
    got, _ = CK._build_arrays_baseline(kernel, ids)
    plain = GF.build_arrays(graph, ids)
    for key in ("raw", "coords", "mu", "sd", "valid", "item_ids", "content_digest"):
        assert np.array_equal(np.asarray(got[key]), np.asarray(plain[key])), key
