"""Run snapshots must bind the real stage1 embeddings, not a nested results/ (Issue #845)."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from tools.stage2_runtime import run_workspace  # noqa: E402
from tools.research.stage2 import launcher  # noqa: E402


def test_embeddings_of_resolves_the_canonical_2018_file():
    tree = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_resid_rq/train_rqvae.py"
    path = launcher.embeddings_of(tree)
    assert path is not None
    assert path == REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy"
    assert path.is_file()


def test_generated_entry_binds_repo_root_and_embeddings():
    entry = run_workspace.ENTRY.format(run_id="run", arm="arm")
    assert "t.REPO_ROOT = REPO" in entry
    assert "launcher.embeddings_of" in entry
