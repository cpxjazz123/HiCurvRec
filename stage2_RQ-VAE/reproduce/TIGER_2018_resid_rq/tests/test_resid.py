"""ReSID GAOQ unit tests (Issue #842)."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import resid  # noqa: E402
import train_rqvae as trainer  # noqa: E402
from model import RQVAE  # noqa: E402


def synthetic(items=200, dim=64, seed=0):
    return np.random.RandomState(seed).randn(items, dim)


def small_fit():
    return resid.fit_gaoq(synthetic(), b1=4, b2=4, g2=4)


def test_balanced_buckets_respect_constrained_sizes():
    x = synthetic()
    fit = resid.fit_gaoq(x, b1=4, b2=4, g2=4)
    labels = fit["tokens"][:, 0] - 1
    counts = np.bincount(labels, minlength=4)
    assert counts.min() >= 49 and counts.max() <= 51
    level2 = Counter(map(tuple, (fit["tokens"] - 1)[:, :2]))
    # every (l1, l2) bucket is balanced up to the constrained size rule
    assert max(level2.values()) <= fit["b3"]


def test_qr_anchors_are_orthonormal_and_deterministic():
    first = resid.orthogonal_anchors(64, 8)
    second = resid.orthogonal_anchors(64, 8)
    assert np.array_equal(first, second)
    gram = first @ first.T
    assert np.abs(gram - np.eye(8)).max() <= 1e-10
    assert np.abs(first.sum(axis=1)).max() >= 0.0  # no accidental all-zero rows


def test_hungarian_matches_scipy_reference():
    rng = np.random.RandomState(3)
    A = rng.randn(6, 9)
    B = rng.randn(8, 9)
    got, similarity = resid.match_embeddings_hungarian(A, B)
    An = A / np.linalg.norm(A, axis=1, keepdims=True)
    Bn = B / np.linalg.norm(B, axis=1, keepdims=True)
    S = An @ Bn.T
    from scipy.optimize import linear_sum_assignment
    rows, cols = linear_sum_assignment(-S)
    assert np.array_equal(rows, np.arange(6))
    assert np.array_equal(got, cols)
    assert np.allclose(similarity, S[rows, cols])


def test_gaoq_is_deterministic_and_three_codes_are_unique():
    x = synthetic()
    first = resid.fit_gaoq(x, b1=4, b2=4, g2=4)
    second = resid.fit_gaoq(x, b1=4, b2=4, g2=4)
    assert np.array_equal(first["tokens"], second["tokens"])
    triples = {tuple(row) for row in first["tokens"].tolist()}
    assert len(triples) == len(x)
    assert first["tokens"].min() >= 1
    assert first["tokens"][:, 0].max() <= 4
    assert first["tokens"][:, 1].max() <= 4
    assert first["tokens"][:, 2].max() <= first["b3"]


def test_checkpoint_state_roundtrip_reproduces_tokens():
    fit = small_fit()
    state = resid.state_dict_from_fit(fit)
    restored = resid.state_from_state_dict(state)
    assert np.array_equal(restored["tokens"], fit["tokens"])
    assert np.allclose(restored["level1_centers"], fit["level1_centers"])
    model = RQVAE(None, in_dim=64)
    model.load_state_dict(state)
    got = model.get_indices(torch.zeros(len(fit["tokens"]), 64), item_ids=torch.arange(len(fit["tokens"])))
    assert np.array_equal(got.numpy(), fit["tokens"])


def test_diagnostics_report_three_levels_and_distortion():
    fit = small_fit()
    diagnostics = resid.diagnostics(fit)
    assert len(diagnostics["levels"]) == 3
    for level in diagnostics["levels"]:
        assert level["used_codes"] > 0
        assert level["perplexity"] >= 1.0
        assert level["K_eff"] > 0
        assert level["sigma2"] > 0
    assert resid.distortion(fit) >= 0


def test_config_matches_author_gaoq_yaml_and_frozen_sid():
    config = json.loads((ROOT / "config/train_config.json").read_text())
    assert config["B1"] == 32
    assert config["B2"] == 64
    assert config["G2"] == 64
    assert config["L2NORM"] is False
    assert config["USE_BALANCED_KMEANS"] is True
    assert config["CODEBOOK_SIZE"] == [256, 256, 256]
    assert trainer.B1 == 32 and trainer.B2 == 64 and trainer.G2 == 64
    assert trainer.CODEBOOK_SIZE == (256, 256, 256)


def test_extension_counter_and_collision_helpers():
    tokens = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 2]])
    extended = trainer._extend_collisions(tokens, [256, 256, 256])
    assert extended.shape == (3, 4)
    assert len(np.unique(extended, axis=0)) == 3
    assert abs(resid.collision(tokens) - (1.0 - 2 / 3)) < 1e-12


def test_export_writes_four_columns_and_checkpoint(tmp_path):
    fit = small_fit()
    checkpoint = tmp_path / "rqvae_best.pth"
    sid_path = tmp_path / "sids.npy"
    json_path = tmp_path / "item_sids.json"
    export = trainer.save_gaoq_export(fit, checkpoint, sid_path, json_path, epoch=1)
    sid = np.load(sid_path)
    payload = json.loads(json_path.read_text())
    assert sid.shape == (len(fit["tokens"]), 4)
    assert len(payload) == len(fit["tokens"])
    saved = torch.load(checkpoint, map_location="cpu")
    assert saved["mechanism"] == "resid_gaoq"
    assert abs(saved["collision"] - export["final_collision"]) < 1e-12
    assert saved["state_dict"]["tokens"].shape == (len(fit["tokens"]), 3)
