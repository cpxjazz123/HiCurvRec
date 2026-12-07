"""The Stage-3 SID gate must read an offline GAOQ checkpoint (Issue #842)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.research.stage2.sid_quality import evaluate  # noqa: E402


def _gaoq_fixture(root: Path) -> tuple[Path, Path]:
    rng = np.random.RandomState(0)
    items = 30
    embeddings = rng.randn(items, 4).astype("float32")
    level1 = np.stack([embeddings[i * 10:(i + 1) * 10].mean(0) for i in range(3)])
    level2 = []
    maps = []
    tokens = []
    for bucket in range(3):
        block = embeddings[bucket * 10:(bucket + 1) * 10]
        centers = np.stack([block[:5].mean(0), block[5:].mean(0)])
        level2.append(centers)
        maps.append(np.array([bucket * 2, bucket * 2 + 1], dtype=np.int64))
        for item in range(10):
            local = item // 5
            tokens.append([bucket + 1, bucket * 2 + 1, item + 1])
    state = {
        "tokens": torch.as_tensor(np.asarray(tokens, dtype=np.int64)),
        "level1_centers": torch.as_tensor(level1),
        "meta_b1": torch.tensor(3), "meta_b2": torch.tensor(2),
        "meta_g2": torch.tensor(2), "meta_b3": torch.tensor(5),
        "meta_l2norm": torch.tensor(0), "meta_balanced": torch.tensor(1),
    }
    for index in range(3):
        state[f"level2_centers_{index}"] = torch.as_tensor(level2[index])
        state[f"level2_maps_{index}"] = torch.as_tensor(maps[index])
    checkpoint = root / "rqvae_best.pth"
    torch.save({"state_dict": state, "mechanism": "resid_gaoq"}, checkpoint)
    sid = root / "item_sids.json"
    payload = {str(i): [*tokens[i], 768] for i in range(items)}
    sid.write_text(json.dumps(payload), encoding="utf-8")
    embeddings_path = root / "embeddings.npy"
    np.save(embeddings_path, embeddings)
    return sid, embeddings_path


def test_offline_gaoq_checkpoint_is_measured_without_an_encoder(tmp_path):
    sid, embeddings = _gaoq_fixture(tmp_path)
    verdict = evaluate(sid, embeddings_path=embeddings)
    assert verdict["allow"] is True, verdict["reason"]
    assert verdict["quant_error"] is not None and verdict["quant_error"] >= 0
    assert verdict["effective_rank"] is not None and verdict["effective_rank"] > 0


def test_gradient_checkpoint_without_encoder_still_refuses(tmp_path):
    sid, embeddings = _gaoq_fixture(tmp_path)
    torch.save({"state_dict": {"rq.vq_layers.0.embed.weight": torch.zeros(2, 4)}},
               tmp_path / "rqvae_best.pth")
    verdict = evaluate(sid, embeddings_path=embeddings)
    assert verdict["allow"] is False
    assert "encoder" in verdict["reason"]
