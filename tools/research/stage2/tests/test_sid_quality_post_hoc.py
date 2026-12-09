"""The Stage-3 SID gate must accept a declared post-hoc checkpoint (Issue #997).

PRQ-KMeans stores only the PCA basis, the codebooks and the level means; there
is no neural encoder, so the quantisation-error diagnostics cannot be measured.
The hard collision condition still applies, and the skip is allowed only for the
checkpoint that explicitly declares ``mechanism="prq_kmeans"`` with its tables.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.research.stage2.sid_quality import evaluate  # noqa: E402


def _fixture(root: Path) -> tuple[Path, Path]:
    rng = np.random.RandomState(0)
    items = 30
    embeddings = rng.randn(items, 8).astype("float32")
    state = {
        "pca_mean": torch.zeros(8),
        "pca_components": torch.eye(8)[:4],
        "mu": torch.zeros(4),
        "codebooks": torch.zeros(3, 8, 4),
    }
    torch.save({"state_dict": state, "mechanism": "prq_kmeans"},
               root / "rqvae_best.pth")
    payload = {str(i): [i % 3, (i // 3) % 3, i // 9, 100 + i] for i in range(items)}
    sid = root / "item_sids.json"
    sid.write_text(json.dumps(payload), encoding="utf-8")
    embeddings_path = root / "embeddings.npy"
    np.save(embeddings_path, embeddings)
    return sid, embeddings_path


def test_declared_post_hoc_checkpoint_skips_only_vector_diagnostics(tmp_path):
    sid, embeddings = _fixture(tmp_path)
    verdict = evaluate(sid, embeddings_path=embeddings)
    assert verdict["allow"] is True, verdict["reason"]
    assert verdict["collision"] == 0.0
    assert verdict["quant_error"] is None and verdict["effective_rank"] is None
    assert "post-hoc" in verdict["reason"]


def test_post_hoc_declaration_without_tables_still_refuses(tmp_path):
    sid, embeddings = _fixture(tmp_path)
    torch.save({"state_dict": {"mu": torch.zeros(4)}, "mechanism": "prq_kmeans"},
               tmp_path / "rqvae_best.pth")
    verdict = evaluate(sid, embeddings_path=embeddings)
    assert verdict["allow"] is False
    assert "encoder" in verdict["reason"]


def test_undeclared_checkpoint_without_encoder_still_refuses(tmp_path):
    sid, embeddings = _fixture(tmp_path)
    torch.save({"state_dict": {"mu": torch.zeros(4)}}, tmp_path / "rqvae_best.pth")
    verdict = evaluate(sid, embeddings_path=embeddings)
    assert verdict["allow"] is False
    assert "encoder" in verdict["reason"]
