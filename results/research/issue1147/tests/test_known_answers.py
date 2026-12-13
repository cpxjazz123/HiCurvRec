import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OUT))
import rerank  # noqa: E402


def test_frozen_counts_and_negative_verdict():
    payload = json.loads((OUT / 'RERANK.json').read_text())
    assert payload['inputs']['candidate_dump_sha256'] == rerank.DUMP_SHA
    assert payload['inputs']['graph_sha256'] == rerank.GRAPH_SHA
    assert payload['counts'] == {
        'queries': 24772,
        'real_candidate_slots': 473704,
        'fallback_slots': 21736,
        'real_edge_pairs': 34710,
        'real_missing_pairs': 438994,
        'reciprocal_edges': 3578,
        'valid_nodes': 2052,
    }
    assert payload['baseline_hits@10'] == 2136
    assert payload['observed_hits@10'] == 2135
    assert payload['controls']['permutations'] == 600
    assert payload['controls']['max'] == 2140
    assert abs(payload['controls']['p'] - 0.08319467554076539) < 1e-15
    assert payload['margin'] == -5
    assert payload['gates'] == {
        'observed_gt_2136': False,
        'margin_ge_8': False,
        'p_lt_0.05': False,
    }
    assert payload['conclusion'] == 'RETRIEVAL_CURVATURE_CLOSED'
