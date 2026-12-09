"""Regression: the export gate resolves reproduce/<arm> source trees."""
from __future__ import annotations
import sys
from pathlib import Path


def test_reproduce_tree_is_a_source_candidate(monkeypatch, tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import export_check
    tree = tmp_path / "stage2_RQ-VAE" / "reproduce" / "TIGER_2018_prq_rq"
    tree.mkdir(parents=True)
    (tree / "train_rqvae.py").write_text("")
    monkeypatch.setattr(export_check, "REPO", tmp_path)
    assert export_check.resolve_tree("TIGER_2018_prq_rq", repo=tmp_path) == tree
