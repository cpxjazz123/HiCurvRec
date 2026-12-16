"""Issue #1100: L1 capacity 512 only; target and model unchanged."""
from __future__ import annotations
import hashlib
from pathlib import Path
import sys
import numpy as np
TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
BASE = ROOT / "stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq"
sys.path.insert(0, str(TREE))
import train_rqvae as T  # noqa: E402


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_codebook_size_is_512_256_256():
    assert T.CODEBOOK_NUM == 3
    assert T.CODEBOOK_SIZE == (512, 256, 256)


def test_target_identity_is_unchanged():
    identity = __import__("json").loads((TREE / "target_identity.json").read_text())
    target = ROOT / identity["path"]
    assert sha(target) == identity["sha256"] == "e0bb9189e6db2dfa755770a63efec0e61ee915ad0f1a6cf2cc0b015994cf6f23"
    with np.load(target, allow_pickle=False) as data:
        assert str(data["content_digest"].item()) == identity["content_digest"]
        assert data["coords"].shape == (9922, 32)
    assert identity["svd_k"] == 64


def test_model_files_are_identical_to_k64_base():
    for name in ("__init__.py", "layers.py", "model.py", "utils.py"):
        assert sha(TREE / "model" / name) == sha(BASE / "model" / name)


def test_trainer_has_no_old_mechanism_components():
    source = (TREE / "train_rqvae.py").read_text().lower()
    for token in ("install_l3_bias", "l3_target_loss", "v26_l1assign", "twohop", "w2", "edge_kernel", "node_potential", "forman", "ollivier", "jaccard", "triangle_closure"):
        assert token not in source, token
    assert "kmeans" not in source or "random_state" in source


def test_kmeans_seed_is_declared():
    source = (TREE / "model/layers.py").read_text()
    assert "random_state=42" in source
