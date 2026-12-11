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


def test_repository_root_matches_the_manifest_prefix():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import export_check
    expected = Path(__file__).resolve().parents[3]
    assert export_check.REPO == expected
    assert (export_check.REPO / "tools" / "stage2_identity" / "export_check.py").is_file()
