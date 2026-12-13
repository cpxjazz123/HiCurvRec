import importlib.util
import json
from pathlib import Path

import pytest

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[2]


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ceiling = _module('ceiling', ROOT / 'results/research/issue1145/ceiling_precheck.py')
build = _module('build_dump', OUT / 'build_dump.py')


def test_ceiling_headroom_and_gate_are_exact():
    rows = [
        {'global_row': 0, 'target_item': 1, 'topk': [{'item': i} for i in [1] + list(range(2, 21))]},
        {'global_row': 1, 'target_item': 99, 'topk': [{'item': i} for i in range(20)]},
        {'global_row': 2, 'target_item': 25, 'topk': [{'item': i} for i in range(10, 30)]},
    ]
    got = ceiling.compute_ceiling(rows, n_eval=3)
    assert got['hits@10'] == 1
    assert got['hits@20'] == 2
    assert got['headroom'] == 1
    assert got['recall@10'] == 1 / 3


def test_capture_normalization_keeps_null_fallback_score():
    row = {
        'global_row': 7, 'target_item': 3, 'query_item': 2,
        'candidates': [{'item': 10 + i, 'score': None if i == 0 else -float(i)} for i in range(20)],
    }
    out = build.normalize_row(row)
    assert out['global_row'] == 7 and out['target_item'] == 3
    assert len(out['topk']) == 20
    assert out['topk'][0]['score'] is None
    assert out['topk'][1]['score'] == -1.0


@pytest.mark.skipif(not (OUT / 'export/candidate_dump.jsonl').exists(), reason='local candidate dump not present')
def test_real_dump_is_aligned_and_preserves_phase1_hits10():
    dump = [json.loads(x) for x in (OUT / 'export/candidate_dump.jsonl').read_text().splitlines() if x.strip()]
    ref = [json.loads(x) for x in (ROOT / 'results/stage3_T5Train/TIGER_2018_graphrecip_k64_base_rq/logs/Amazon_2018_Instruments/Dec-10-2026_05-53-27/predictions/rank0.jsonl').read_text().splitlines() if x.strip()]
    assert len(dump) == len(ref) == 24772
    hits10 = hits20 = hits10_beam = hits20_beam = 0
    for i, (row, old) in enumerate(zip(dump, ref)):
        assert row['global_row'] == old['global_row'] == i
        assert row['target_item'] == old['target_item']
        assert len(row['topk']) == 20
        top = [c['item'] for c in row['topk']]
        hits10 += int(row['target_item'] in top[:10])
        hits20 += int(row['target_item'] in top[:20])
        real = [c['item'] for c in row['topk'] if c['score'] is not None]
        hits10_beam += int(row['target_item'] in real[:10])
        hits20_beam += int(row['target_item'] in real[:20])
    assert (hits10, hits20) == (2136, 2673)
    assert (hits10_beam, hits20_beam) == (2136, 2657)
