"""Regression test for the pre-run determinism gate (Issue #995).

CUDA sparse SpMM accumulates in a non-deterministic order, so the offline
APPNP input (``build_fused_input``) produced different first-batch hashes on
two identical fresh runs and the gate refused the ARM.  The test runs the
trainer's own APPNP stage in two fresh interpreter processes and requires the
same fused-input bytes.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
REPO = TREE.parents[2]


def _hash_fused() -> str:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("GENREC_SINGLE_GPU", "1")
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(TREE))
    import torch
    from tools.mcp_shared.determinism import core
    core.seed_everything(42)
    core.strict_determinism()
    import gris
    import train_rqvae as trainer
    embeddings = trainer.load_embeddings(trainer.EMBEDDING_FILE)
    graph = gris.load_behavior_graph(trainer.REPO_ROOT)
    fused, _, _ = trainer.build_fused_input(embeddings, graph)
    return hashlib.sha256(fused.numpy().tobytes()).hexdigest()


def _run_hash() -> str:
    env = {**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "GENREC_SINGLE_GPU": "1"}
    done = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--hash"],
                          env=env, cwd=REPO, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, timeout=900)
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout.strip().splitlines()[-1]


def test_apnp_fused_input_is_deterministic_across_processes():
    assert _run_hash() == _run_hash()


if __name__ == "__main__" and "--hash" in sys.argv:
    print(_hash_fused())
