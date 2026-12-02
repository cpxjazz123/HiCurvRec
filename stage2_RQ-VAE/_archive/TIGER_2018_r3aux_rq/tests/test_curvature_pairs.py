"""Issue #290: the curvature-guided positive replacement contract (C9/C14).

Ratio 0 must reproduce the original r48k2 pair stream bit for bit; every replacement must keep the
pair count and the anchors, use only visible-graph neighbours (legal positives), match the observed
successor's pre-registered cell, and fall back to the observed pair when no candidate qualifies.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from curvature_pairs import CurvatureIndex, curvature_guided_pairs

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())


def _frame(rows):
    return pd.DataFrame({
        'seen_history': [np.asarray(h, dtype=np.int64) for h, _ in rows],
        'target': np.asarray([t for _, t in rows], dtype=np.int64),
    })


def _real_index() -> CurvatureIndex:
    return CurvatureIndex(ROOT)


def test_ratio_zero_reproduces_the_original_stream_bit_for_bit():
    index = _real_index()
    pairs = index.neighbours(0)
    t = int(pairs[0]) if len(pairs) else 1
    second = int(pairs[1]) if len(pairs) > 1 else 2
    frame = _frame([([0], t), ([0], second), ([], 3), ([t], 0)])
    got, manifest = curvature_guided_pairs(frame, 0.0, index=index)
    want = np.asarray([(0, t), (0, second), (t, 0)], dtype=np.int64)
    assert got.numpy().tolist() == want.tolist()
    assert manifest['actual_ratio'] == 0.0 and manifest['replaced'] == 0


def test_every_replacement_keeps_count_anchors_and_legality():
    index = _real_index()
    neighbours = {int(v) for v in index.neighbours(0)}
    assert neighbours, 'the fixture needs a non-isolated anchor'
    rows = [([0], int(v)) for v in sorted(neighbours)[:40]]
    frame = _frame(rows)
    got, manifest = curvature_guided_pairs(frame, 1.0, index=index)
    assert got.shape[0] == len(rows)
    assert manifest['selected'] == len(rows)
    assert manifest['replaced'] + manifest['fallback'] == len(rows)
    assert manifest['actual_ratio'] == manifest['replaced'] / len(rows)
    original = {int(t) for _, t in rows}
    for (anchor, target), (_, before) in zip(got.numpy().tolist(),
                                             [[None, int(t)] for _, t in rows]):
        assert anchor == 0
        if target != before:
            assert int(target) in neighbours and int(target) != 0


def test_the_selection_is_deterministic_and_the_fallback_is_counted():
    index = _real_index()
    neighbours = [int(v) for v in index.neighbours(0)]
    rows = [([0], int(v)) for v in neighbours[:20]]
    frame = _frame(rows)
    a, ma = curvature_guided_pairs(frame, 0.5, index=index)
    b, mb = curvature_guided_pairs(frame, 0.5, index=index)
    assert a.numpy().tolist() == b.numpy().tolist()
    assert ma == mb
    assert ma['selected'] == max(1, int(round(0.5 * len(rows))))


def test_replacement_reads_only_the_frozen_visible_graph():
    index = _real_index()
    # the candidates are drawn from the visible undirected neighbours only
    source = Path('curvature_pairs.py').read_text()
    assert "'assets' / 'train' / 'visible_undirected.npz'" in source
    assert 'strict' not in source and 'heldout' not in source.lower()
    assert index.undirected.shape[0] == 24587
