"""Issue #842: same-input comparison against author GAOQ (45c1c6a2).

Runs the author's ``model/gaoq.py::GAOQ.gaoq`` and the candidate
``resid.fit_gaoq`` on the frozen 9922x768 sentence_t5 matrix and reports the
label-level agreement, plus the anchor and distortion checks.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_resid_rq"
AUTHOR = REPO / "reprodce_data/code/ReSID"
EMBEDDINGS = REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy"
for path in (TREE, AUTHOR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import resid  # noqa: E402


def author_module():
    spec = importlib.util.spec_from_file_location("author_gaoq", AUTHOR / "model/gaoq.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    x = np.load(EMBEDDINGS).astype(np.float64)
    module = author_module()
    shim = object.__new__(module.GAOQ)
    shim.args = SimpleNamespace(b1=32, b2=64, g2=64, l2norm=False,
                                use_balancedkmeans=True)

    started = time.time()
    frame = module.GAOQ.gaoq(shim, x)
    author_seconds = time.time() - started
    author_tokens = frame[["codebook1_id", "codebook2_id", "codebook3_id"]].to_numpy(dtype=np.int64)

    started = time.time()
    fit = resid.fit_gaoq(x)
    candidate_seconds = time.time() - started
    candidate_tokens = fit["tokens"]

    differing_rows = int((author_tokens != candidate_tokens).any(axis=1).sum())
    differing_cells = int((author_tokens != candidate_tokens).sum())
    gram = fit["global2_centers"] @ fit["global2_centers"].T
    payload = {
        "author_commit": "45c1c6a23a370256d07be6e34cde20ff05a3686b",
        "inputs": {
            "path": str(EMBEDDINGS.relative_to(REPO)),
            "shape": list(x.shape),
            "sha256": __import__("hashlib").sha256(EMBEDDINGS.read_bytes()).hexdigest(),
        },
        "parameters": {"b1": 32, "b2": 64, "g2": 64, "l2norm": False,
                       "use_balancedkmeans": True},
        "author_seconds": round(author_seconds, 2),
        "candidate_seconds": round(candidate_seconds, 2),
        "differing_rows": differing_rows,
        "differing_cells": differing_cells,
        "rows": int(len(x)),
        "author_collision": float(1.0 - len({tuple(row) for row in author_tokens}) / len(x)),
        "candidate_collision": resid.collision(candidate_tokens),
        "author_b3": int(author_tokens[:, 2].max()),
        "candidate_b3": int(fit["b3"]),
        "global2_anchor_orthogonality_error": float(np.abs(gram - np.eye(gram.shape[0])).max()),
        "candidate_codes_max": [int(value) for value in candidate_tokens.max(axis=0)],
        "candidate_distortion": resid.distortion(fit),
        "diagnostics": resid.diagnostics(fit),
        "pass": differing_rows == 0,
    }
    output = Path(__file__).resolve().parent / "author_comparison.json"
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in
                      ("differing_rows", "differing_cells", "author_seconds",
                       "candidate_seconds", "author_b3", "candidate_b3",
                       "candidate_distortion", "pass")}, indent=1))
    if differing_rows:
        raise SystemExit("candidate GAOQ differs from the author implementation")


if __name__ == "__main__":
    main()
