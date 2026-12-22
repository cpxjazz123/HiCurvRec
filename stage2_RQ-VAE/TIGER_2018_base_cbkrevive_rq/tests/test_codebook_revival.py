"""Issue #1210 candidate tests: periodic data-driven dead-code revival."""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

def _tree_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "train_rqvae.py").is_file() and (
                parent / "config" / "train_config.json").is_file():
            return parent
    raise RuntimeError("candidate tree root not found")


TREE = _tree_root()
ROOT = next(parent for parent in TREE.parents if (parent / "stage2_RQ-VAE").is_dir())
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))

from distances import build_distance  # noqa: E402
from model import RQVAE  # noqa: E402


def _config():
    return SimpleNamespace(
        hidden_sizes=[8],
        codebook_num=2,
        codebook_size=(8, 8),
        codebook_dim=4,
        dropout=0.0,
        beta=0.25,
        vq_type="vq",
        ema_decay=0.99,
        fix_code_embs=False,
        sk_epsilon=-1.0,
        sk_iters=0,
    )


def _model_and_embeddings():
    torch.manual_seed(123)
    embeddings = torch.randn(64, 6)
    model = RQVAE(_config(), in_dim=6, distance=build_distance())
    with torch.no_grad():
        for layer in model.rq.vq_layers:
            layer.embed.weight.zero_()
    return model, embeddings


def test_revival_replaces_only_dead_codes_with_current_training_residuals():
    model, embeddings = _model_and_embeddings()
    initial = [layer.embed.weight.detach().clone() for layer in model.rq.vq_layers]
    report = model.revive_dead_codes(embeddings)
    assert len(report) == 2
    for level, stats in enumerate(report):
        assert stats["before_used"] == 1
        assert stats["dead_before"] == 7
        assert stats["revived"] == 7
        assert stats["after_used"] == 8
        assert stats["after_dead"] == 0
        # Entry 0 was the active code (all-zero assignment tie) and stays untouched.
        assert torch.equal(model.rq.vq_layers[level].embed.weight[0],
                           initial[level][0])
        # Revived entries are actual encoder residual vectors, not random/hash buckets.
        assert not torch.allclose(model.rq.vq_layers[level].embed.weight[0],
                                  model.rq.vq_layers[level].embed.weight[1])
        assert torch.isfinite(model.rq.vq_layers[level].embed.weight).all()


def test_revival_is_a_noop_when_no_codes_are_dead_and_is_deterministic():
    model, embeddings = _model_and_embeddings()
    model.revive_dead_codes(embeddings)
    before = [layer.embed.weight.detach().clone() for layer in model.rq.vq_layers]
    report = model.revive_dead_codes(embeddings)
    assert all(stats["dead_before"] == 0 for stats in report)
    assert all(stats["revived"] == 0 for stats in report)
    for layer, snapshot in zip(model.rq.vq_layers, before):
        assert torch.equal(layer.embed.weight, snapshot)

    model2, embeddings2 = _model_and_embeddings()
    model1, embeddings1 = _model_and_embeddings()
    model1.revive_dead_codes(embeddings1)
    model2.revive_dead_codes(embeddings2)
    for left, right in zip(model1.rq.vq_layers, model2.rq.vq_layers):
        assert torch.equal(left.embed.weight, right.embed.weight)


def test_candidate_preserves_frozen_config_and_identity():
    config_bytes = (TREE / "config" / "train_config.json").read_bytes()
    assert hashlib.sha256(config_bytes).hexdigest() == (
        "00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64")
    source = (TREE / "train_rqvae.py").read_text(encoding="utf-8")
    arm = re.search(r'^ARM_NAME = "([^"]+)"', source, re.MULTILINE)
    assert arm and arm.group(1) == "TIGER_2018_base_cbkrevive_rq"
    assert "CODEBOOK_REVIVAL_INTERVAL = 10" in source
    assert "revive_dead_codes" in source
    # Static white-box boundary: no behavior graph/motif/hyperbolic supervision imports.
    for path in list((TREE / "model").glob("*.py")) + [TREE / "train_rqvae.py"]:
        text = path.read_text(encoding="utf-8").lower()
        for forbidden in ("behavior_graph", "motif", "hyperbolic", "graphcoord"):
            assert forbidden not in text, (path, forbidden)
