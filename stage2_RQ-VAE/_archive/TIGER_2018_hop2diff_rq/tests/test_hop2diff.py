"""Known-answer and interface tests for the issue #369 mechanism."""
from __future__ import annotations

import tempfile
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(TREE))
import hop2diff as H  # noqa: E402

SEQUENCES = [[0, 1, 2], [0, 1], [2, 1]]


def _targets():
    built = H.build_targets(SEQUENCES, 4)
    return built


def test_hand_computed_edges_and_targets():
    built = _targets()
    assert built["edges"].tolist() == [[0, 1, 2], [1, 2, 2]]
    anchors, support, probs = built["anchor_ids"], built["support_ids"], built["target_probs"]
    assert anchors.tolist() == [0, 1, 2]
    expect = {
        0: ([1, 2], [0.8, 0.2]),
        1: ([0, 2], [0.5, 0.5]),
        2: ([1, 0], [0.8, 0.2]),
    }
    for row, anchor in enumerate(anchors.tolist()):
        items, weights = expect[anchor]
        assert support[row].tolist() == items + [-1] * (H.TOP_K - 2)
        assert np.allclose(probs[row, :2], weights, atol=1e-7)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)


def test_isolated_item_has_no_target():
    built = H.build_targets(SEQUENCES, 5)
    assert 3 not in built["anchor_ids"].tolist()
    assert 4 not in built["anchor_ids"].tolist()


def test_tie_break_uses_smaller_item_id():
    built = _targets()
    support, probs = built["support_ids"], built["target_probs"]
    rows = {int(a): row for row, a in enumerate(built["anchor_ids"].tolist())}
    assert support[rows[1]].tolist()[:2] == [0, 2]
    assert np.allclose(probs[rows[1], :2], [0.5, 0.5])


def test_soft_assignment_known_answer():
    codebook = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    latent = torch.tensor([[0.9]], dtype=torch.float64)
    q = H.coarse_soft_assignment(codebook, latent)
    assert q.shape == (1, 2)
    assert float(q[0, 0]) == pytest.approx(0.01798620996209155, abs=1e-12)
    assert float(q[0, 1]) == pytest.approx(0.9820137900379085, abs=1e-12)


def test_kl_known_answer_and_masking():
    q_anchor = torch.tensor([[1.0, 0.0]])
    q_support = torch.tensor([[[0.9, 0.1], [0.1, 0.9]]])
    probs = torch.tensor([[1.0, 0.0]])
    mask = torch.tensor([[True, True]])
    loss, stats = H.diffusion_kl(q_anchor, q_support, probs, mask)
    assert float(loss) == pytest.approx(0.10536051565782628, abs=1e-6)
    assert stats["twohop_valid_rows"] == 1
    masked, _ = H.diffusion_kl(q_anchor, q_support, probs, torch.tensor([[True, False]]))
    assert float(masked) == pytest.approx(0.0, abs=1e-7)


def test_zero_support_is_finite_zero():
    q_anchor = torch.tensor([[1.0, 0.0]])
    q_support = torch.tensor([[[0.0, 1.0]]])
    loss, stats = H.diffusion_kl(q_anchor, q_support, torch.tensor([[1.0]]), torch.tensor([[True]]))
    assert torch.isfinite(loss)
    assert float(loss) == 0.0
    assert stats["twohop_valid_rows"] == 0


def test_real_target_table_loads_and_is_frozen():
    targets = H.TwoHopTargets()
    assert targets.anchor_ids.numel() == 9913
    assert targets.support_ids.shape[1] == 32
    sums = targets.target_probs.sum(axis=1)
    assert float(sums.min()) >= 1 - 1e-5
    assert float(sums.max()) <= 1 + 1e-5


def test_loader_rejects_wrong_digest_and_mapping():
    real = H.TwoHopTargets(expected_digest=None)
    arrays = {
        "anchor_ids": real.anchor_ids.numpy(),
        "support_ids": real.support_ids.numpy(),
        "target_probs": real.target_probs.numpy(),
        "item_ids": np.arange(9922, dtype="<i8"),
        "train_sha256": np.asarray(H.TRAIN_SHA256),
        "items_sha256": np.asarray(H.ITEMS_SHA256),
        "graph_sha256": np.asarray(H.GRAPH_SHA256),
    }
    arrays["content_digest"] = np.asarray(
        H.targets_digest(arrays["anchor_ids"], arrays["support_ids"], arrays["target_probs"], arrays["item_ids"])
    )
    with tempfile.TemporaryDirectory(dir=TREE) as temporary:
        path = Path(temporary) / "targets.npz"
        np.savez(path, **arrays)
        with pytest.raises(ValueError):
            H.TwoHopTargets(expected_digest="deadbeef", path=path)
        broken = dict(arrays)
        broken["item_ids"] = np.arange(1, 9923, dtype="<i8")
        broken["content_digest"] = np.asarray(
            H.targets_digest(broken["anchor_ids"], broken["support_ids"], broken["target_probs"], broken["item_ids"])
        )
        bad = Path(temporary) / "broken.npz"
        np.savez(bad, **broken)
        with pytest.raises(ValueError):
            H.TwoHopTargets(expected_digest=None, path=bad)


def test_weight_zero_is_a_noop():
    embeddings = torch.randn(9922, 768)
    diffusion = H.TwoHopDiffusion(ROOT, embeddings, torch.device("cpu"))
    anchors = torch.tensor([0, 1, 2])
    loss, stats = diffusion.loss(None, anchors, weight=0.0)
    assert float(loss) == 0.0
    assert stats["twohop_kl"] == 0.0 and stats["twohop_valid_rows"] == 0
    assert anchors.grad is None
