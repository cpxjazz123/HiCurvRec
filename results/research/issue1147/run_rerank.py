"""Run the frozen #1147 observed rerank and 600 degree-matched controls."""
from __future__ import annotations
import hashlib, json, time
from pathlib import Path
import numpy as np
import rerank

OUT = Path(__file__).resolve().parent


def main() -> int:
    t0 = time.time()
    result = rerank.evaluate()
    data = result['data']; graph = result['graph']
    hit = result['per_row_hit']
    row_hit_sha = hashlib.sha256(np.asarray(hit, dtype=np.uint8).tobytes()).hexdigest()
    payload = {
        'schema': 'genrec.issue1147.rerank/1',
        'issue': 1147,
        'inputs': {
            'candidate_dump': str(rerank.DUMP),
            'candidate_dump_sha256': rerank.DUMP_SHA,
            'graph': str(rerank.GRAPH),
            'graph_sha256': rerank.GRAPH_SHA,
            'sid_sha256': '221404d6e4e086514173318cd3c78032fca3df120a3b2c793624f30e5df792e0',
            'stage3_checkpoint_sha256': 'e9d01a7fdb7b8ff3827b93732e0982a273caf9f67d6351410bf9a9627518786b',
        },
        'counts': {
            'queries': data['n'],
            'real_candidate_slots': int(data['real'].sum()),
            'fallback_slots': int((~data['real']).sum()),
            'real_edge_pairs': int(((data['edge_idx'] >= 0) & data['real']).sum()),
            'real_missing_pairs': int(((data['edge_idx'] < 0) & data['real']).sum()),
            'reciprocal_edges': graph['n_edges'],
            'valid_nodes': graph['n_valid_nodes'],
        },
        'baseline_hits@10': result['baseline'],
        'observed_hits@10': result['observed'],
        'observed_row_hit_sha256': row_hit_sha,
        'controls': {
            'seeds': list(rerank.SEEDS),
            'permutations': len(result['control']),
            'hits': [int(x) for x in result['control']],
            'max': int(result['control'].max()),
            'mean': float(result['control'].mean()),
            'p': float(result['p']),
        },
        'margin': int(result['margin']),
        'gates': result['gates'],
        'passed': bool(result['passed']),
        'conclusion': 'RERANK_PASS' if result['passed'] else 'RETRIEVAL_CURVATURE_CLOSED',
        'wall_seconds': round(time.time() - t0, 3),
    }
    (OUT / 'RERANK.json').write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps(payload, indent=2))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
