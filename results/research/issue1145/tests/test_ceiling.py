from __future__ import annotations

import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "stage1_GeneEmbedding").is_dir() and (p / "stage2_RQ-VAE").is_dir())
sys.path.insert(0, str(ROOT / "results/research/issue1145"))
import ceiling_precheck as C  # noqa: E402


def _row(target, top):
    return {"target_item": target, "topk": [{"item": item} for item in top]}


def test_headroom_and_recall_counts():
    top = list(range(20))
    rows = [_row(5, top), _row(15, top), _row(99, top)]
    result = C.compute_ceiling(rows, n_eval=3)
    assert result["hits@10"] == 1
    assert result["hits@20"] == 2
    assert result["headroom"] == 1
    assert result["recall@10"] == 1 / 3
    assert result["recall@20"] == 2 / 3


def test_short_candidate_list_is_rejected():
    rows = [_row(5, list(range(19)))]
    try:
        C.compute_ceiling(rows)
    except ValueError:
        return
    raise AssertionError("expected a short-list error")
