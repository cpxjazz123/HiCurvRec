"""The snapshot path must not be mistaken for the repository root (Issue #997).

The immutable run snapshot lives under ``results/stage2_RQ-VAE/_runs/...`` and
the repository's ``results`` directory itself contains a ``results`` child, so
a two-marker probe resolves to ``<repo>/results`` and the embedding path breaks.
The root marker set is the one the other Stage2 trees use.
"""
from __future__ import annotations

import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))

import train_rqvae  # noqa: E402


def test_repository_root_ignores_a_results_ancestor(tmp_path):
    root = tmp_path / "repo"
    (root / "stage1_GeneEmbedding").mkdir(parents=True)
    (root / "stage2_RQ-VAE").mkdir()
    src = root / "results" / "stage2_RQ-VAE" / "_runs" / "run" / "ARM" / "src"
    src.mkdir(parents=True)
    (root / "results" / "results").mkdir()
    entry = src / "train_rqvae.py"
    entry.write_text("")
    assert train_rqvae._repository_root(entry) == root
