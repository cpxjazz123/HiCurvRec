from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.research.determinism import core

def test_seed_and_kmeans_factory_are_deterministic():
    core.seed_everything(7)
    a = core.kmeans_factory(random_state=7)(n_clusters=3).fit([[0.0], [1.0], [2.0], [3.0]])
    core.seed_everything(7)
    b = core.kmeans_factory(random_state=7)(n_clusters=3).fit([[0.0], [1.0], [2.0], [3.0]])
    assert (a.cluster_centers_ == b.cluster_centers_).all()

def test_hash_helpers():
    import torch
    assert core.hash_tensors([torch.tensor([1, 2])]) == core.hash_tensors([torch.tensor([1, 2])])
    assert core.hash_tensors([torch.tensor([1, 2])]) != core.hash_tensors([torch.tensor([1, 3])])
