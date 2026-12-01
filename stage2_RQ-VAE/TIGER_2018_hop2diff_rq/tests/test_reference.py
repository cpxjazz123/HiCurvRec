"""Independent exact-arithmetic reference vs the production float path."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import hop2diff as H  # noqa: E402
import reference as R  # noqa: E402


def _sequences(n_items=9, rows=14, seed=7):
    rng = random.Random(seed)
    sequences = []
    for _ in range(rows):
        length = rng.randint(2, 6)
        sequences.append([rng.randrange(n_items) for _ in range(length)])
    return sequences


def test_diffusion_targets_match_reference():
    sequences = _sequences()
    built = H.build_targets(sequences, 9)
    reference = R.diffusion_targets(sequences, 9)
    rows = {int(anchor): index for index, anchor in enumerate(built["anchor_ids"].tolist())}
    assert set(rows) == set(reference)
    for anchor, expected in reference.items():
        row = rows[anchor]
        width = len(expected)
        got_items = built["support_ids"][row, :width].tolist()
        got_probs = built["target_probs"][row, :width].tolist()
        assert got_items == [item for item, _ in expected]
        for got, (_, want) in zip(got_probs, expected):
            assert abs(got - want) < 2e-7
        assert built["support_ids"][row, width:].tolist() == [-1] * (H.TOP_K - width)


def test_soft_assignment_matches_reference():
    rng = random.Random(11)
    codebook = torch.tensor([[rng.uniform(-1, 1), rng.uniform(-1, 1)] for _ in range(5)], dtype=torch.float64)
    latent = torch.tensor([[rng.uniform(-1, 1), rng.uniform(-1, 1)] for _ in range(4)], dtype=torch.float64)
    got = H.coarse_soft_assignment(codebook, latent).numpy()
    want = [R.soft_assignment(codebook.tolist(), row) for row in latent.tolist()]
    assert abs(got - torch.tensor(want, dtype=torch.float64).numpy()).max() < 1e-12


def test_kl_matches_reference():
    target = [0.7, 0.2, 0.1]
    model = [0.5, 0.3, 0.2]
    q_support = [[[model[0], 1 - model[0], 0.0],
                  [model[1], 1 - model[1], 0.0],
                  [model[2], 1 - model[2], 0.0]]]
    got = H.diffusion_kl(
        torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64),
        torch.tensor(q_support, dtype=torch.float64),
        torch.tensor([target], dtype=torch.float64),
        torch.tensor([[True, True, True]]),
    )[0]
    assert abs(float(got) - R.kl_divergence(target, model)) < 1e-12
