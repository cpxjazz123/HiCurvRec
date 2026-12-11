"""Regression: SID quality resolves the trainer of reproduce/<arm> trees."""
from __future__ import annotations
import sys
from pathlib import Path


def test_reproduce_tree_trainer_supplies_the_embedding_path(monkeypatch, tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import sid_quality

    root = tmp_path
    trainer = root / "stage2_RQ-VAE" / "reproduce" / "TIGER_2018_prq_rq" / "train_rqvae.py"
    trainer.parent.mkdir(parents=True)
    trainer.write_text('EMBEDDING_FILE = REPO_ROOT / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy"\n')
    sid = root / "results" / "stage2_RQ-VAE" / "TIGER_2018_prq_rq" / "item_sids.json"
    sid.parent.mkdir(parents=True)
    sid.write_text("{}")

    monkeypatch.setattr(sid_quality, "repo_root", lambda: root)
    got = sid_quality._embeddings_for_sid(sid)
    assert got == root / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy"
