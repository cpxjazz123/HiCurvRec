"""Loader for the 2018 training behavior graph asset (assets/behavior_graph_2018/).

The asset applies the frozen construction of results/research/behavior_graph/metadata.json
(E = the consecutive pairs of the training sequences, in order, undirected, deduplicated; the node
id = the stage 0 item id) to the 2018 train.parquet.  The infra graph itself is the 2023
generation, so the 2018 analysis must not mix it (the 2018-only rule).

    from tools.graph_infra.behavior_graph_2018 import load
    graph = load()          # verifies every sha256 in metadata.json
    graph.undirected        # the scipy CSR (9,922 x 9,922)
    graph.forward, graph.reverse, graph.item_ids, graph.metadata
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "assets" / "behavior_graph_2018"


@dataclass
class BehaviorGraph2018:
    forward: sp.csr_matrix
    reverse: sp.csr_matrix
    undirected: sp.csr_matrix
    item_ids: np.ndarray
    metadata: dict


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _csr(path: Path) -> sp.csr_matrix:
    data = np.load(path)
    return sp.csr_matrix((data["data"], data["indices"], data["indptr"]),
                         shape=tuple(int(x) for x in data["shape"]))


def load(root: Path | str = DEFAULT_ROOT, verify: bool = True) -> BehaviorGraph2018:
    root = Path(root)
    metadata = json.loads((root / "metadata.json").read_text())
    if verify:
        for name, spec in metadata["arrays"].items():
            assert _sha(root / spec["file"]) == spec["sha256"], f"asset hash mismatch: {name}"
        ids = metadata["item_ids"]
        assert _sha(root / ids["file"]) == ids["sha256"], "asset hash mismatch: item_ids"
    graph = BehaviorGraph2018(
        forward=_csr(root / "forward.npz"), reverse=_csr(root / "reverse.npz"),
        undirected=_csr(root / "undirected.npz"),
        item_ids=np.load(root / "item_ids.npy"), metadata=metadata)
    assert graph.undirected.shape == (metadata["nodes"], metadata["nodes"])
    assert graph.undirected.nnz // 2 == metadata["edges_undirected"]
    return graph
