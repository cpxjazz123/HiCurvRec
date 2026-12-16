"""Issue #1104: A_union=B+B^T, T_union differs, phase-1 target preserved for rec."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import sys
import numpy as np
TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
BASE = ROOT / "stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq"
sys.path.insert(0, str(TREE))
import geokernel_v36_recip as GK  # noqa: E402
import graphrecip as GM3  # noqa: E402
import k64_coords as K64  # noqa: E402
import uniongraph as UG  # noqa: E402
import train_rqvae as T  # noqa: E402


def _target():
    path = ROOT.joinpath(*GK.TARGET_REL)
    with np.load(path, allow_pickle=False) as d:
        return path, np.asarray(d["item_ids"], dtype=np.int64), np.asarray(d["coords"], dtype=np.float32), str(d["content_digest"].item())


def test_union_adjacency_is_binary_symmetric_and_has_all_edges():
    graph = GM3.load_forward(ROOT.joinpath(*GM3.FORWARD_REL))
    b = GM3.binary_forward(graph)
    a = UG.union_adjacency(graph)
    assert (a - a.T).nnz == 0
    assert np.all(a.diagonal() == 0.0)
    assert np.all(a.data == 1.0)
    expected = (b + b.T).tocsr(); expected.setdiag(0.0); expected.eliminate_zeros(); expected.data[:] = 1.0
    assert (a != expected).nnz == 0
    for row, col in zip(*b.nonzero()):
        assert a[int(row), int(col)] == 1.0
        assert a[int(col), int(row)] == 1.0


def test_union_target_differs_from_reciprocal_target():
    graph = GM3.load_forward(ROOT.joinpath(*GM3.FORWARD_REL))
    path, ids, coords, digest = _target()
    arrays, identity = UG.build_target(graph, ids, seed=42, rank=32)
    assert arrays["coords"].shape == (9922, 32)
    assert identity["svd_k"] == 64
    assert identity["seed"] == 42 and identity["rank"] == 32
    assert str(arrays["content_digest"]) != digest
    assert np.array_equal(arrays["coords"], coords) is False
    rec, _ = K64.build_arrays(GM3.reciprocal_adjacency(graph), ids, seed=42, rank=32)
    assert np.array_equal(rec["coords"], coords)
    assert str(rec["content_digest"]) == digest
    assert np.array_equal(rec["coords"], arrays["coords"]) is False


def test_codebook_is_fixed_256_and_model_matches_base():
    assert T.CODEBOOK_SIZE == (256, 256, 256)
    assert T.CODEBOOK_NUM == 3
    for name in ("__init__.py", "layers.py", "model.py", "utils.py"):
        h = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
        assert h(TREE / "model" / name) == h(BASE / "model" / name)


def test_source_has_no_old_mechanism_components():
    source = (TREE / "train_rqvae.py").read_text().lower()
    for token in ("install_l3_bias", "l3_target_loss", "v26_l1assign", "twohop", "edge_kernel", "node_potential", "l1_codebook_size"):
        assert token not in source, token
    for name in ("uniongraph.py", "train_rqvae.py"):
        src = (TREE / name).read_text().lower()
        for token in ("forman", "degree", "ollivier", "jaccard", "triangle_closure"):
            assert token not in src, (name, token)
