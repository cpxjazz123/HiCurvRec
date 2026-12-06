#!/usr/bin/env python3
"""Issue #779 author-code comparison: FAISS FullDataOPQEncoder vs candidate.

Runs under the Stage 3 interpreter (the only local environment with FAISS).
The author's OPQ2,IVF1,PQ2x8 index is trained on a fixed random corpus; its
rotation, two PQ codebooks and the IVF1 centroid are extracted and installed in
the candidate's OPQ2Layer.  The candidate must reproduce the author's
[c1,c2] codes exactly.  The IVF1 centroid is an author FAISS implementation
detail absent from the paper's RQ-OPQ formula; the Stage 2 candidate keeps its
center at zero and the alignment harness sets it for this comparison.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
AUTHOR = REPO / "reprodce_data/code/onesearch-family/rq-opq/rq_opq.py"
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_rqopq_rq"
OUT = HERE / "AUTHOR_CODES.json"
sys.path.insert(0, str(TREE))

import torch  # noqa: E402
import faiss  # noqa: E402
from distances import build_distance  # noqa: E402
from model.opq import OPQ2Layer  # noqa: E402


def load_author():
    spec = importlib.util.spec_from_file_location("rq_opq_author", AUTHOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    author = load_author()
    rs = np.random.RandomState(0)
    corpus = rs.randn(12000, 32).astype("float32")
    query = corpus[:1000]
    encoder = author.FullDataOPQEncoder(n_codebook=2, codebook_size=256)
    encoder.train(corpus)
    author_codes = np.asarray(encoder.encode(query), dtype=np.int64)
    index = encoder.index
    transform = index.chain.at(0)
    basis = np.eye(32, dtype="float32")
    M = np.stack([np.asarray(transform.apply_py(basis[i:i + 1]))[0] for i in range(32)])
    ivf = faiss.downcast_index(index.index)
    centroids = faiss.vector_to_array(ivf.pq.centroids).reshape(2, 256, 16)
    center = np.asarray(ivf.quantizer.reconstruct(0), dtype="float32")

    layer = OPQ2Layer(distance=build_distance())
    with torch.no_grad():
        layer.R.copy_(torch.tensor(M.T))  # x @ R.T == x @ M
        layer.center.copy_(torch.tensor(center))
        layer.codebooks[0].weight.copy_(torch.tensor(centroids[0]))
        layer.codebooks[1].weight.copy_(torch.tensor(centroids[1]))
    with torch.no_grad():
        _, _, _, candidate = layer(torch.tensor(query))
    candidate_codes = candidate.cpu().numpy().astype(np.int64)
    mismatches = int((candidate_codes != author_codes).any(axis=1).sum())
    result = {
        "author": "onesearch-family@1fbb444b/rq-opq/rq_opq.py::FullDataOPQEncoder",
        "index_factory": "OPQ2,IVF1,PQ2x8",
        "faiss_version": faiss.__version__,
        "corpus": 12000,
        "queries": 1000,
        "seed": 0,
        "candidate_R_convention": "R = M.T, so x @ R.T == author x @ M",
        "candidate_center": "author IVF1 centroid",
        "rotation_orthogonality_error": float(np.abs(M.T @ M - np.eye(32)).max()),
        "ivf1_center_norm": float(np.linalg.norm(center)),
        "mismatches": mismatches,
        "author_codes_sha256": hashlib.sha256(author_codes.tobytes()).hexdigest(),
        "candidate_codes_sha256": hashlib.sha256(candidate_codes.tobytes()).hexdigest(),
        "author_codes": author_codes[:5].tolist(),
        "candidate_codes": candidate_codes[:5].tolist(),
        "passed": mismatches == 0,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
