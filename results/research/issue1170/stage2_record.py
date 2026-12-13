"""Issue #1170: Stage2 metrics and G2 (read-only)."""
from __future__ import annotations
import hashlib, json, math
from collections import Counter
from pathlib import Path

SID = Path('results/stage2_RQ-VAE/_runs/stage2_3727f119348042f7bfb443bf51dbb9a2/TIGER_2018_graphrecip_v62_prefanchor_rq/result/item_sids.json')
PHASE = Path('results/stage2_RQ-VAE/_runs/stage2_e470cad7baa2487290563e27dc69d40d/TIGER_2018_graphrecip_k64_base_rq/result/item_sids.json')
OUT = Path('results/stage2_RQ-VAE/TIGER_2018_graphrecip_v62_prefanchor_rq/stage2_metrics')
RESULT = Path('results/research/issue1170/STAGE2_METRICS.json')

def load(p):
    d = json.loads(Path(p).read_text())
    return [tuple(int(x) for x in d[str(i)]) for i in range(len(d))]

def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0

def entropy(values):
    c = Counter(values); n = len(values)
    return -sum(v / n * math.log2(v / n) for v in c.values())

def main():
    data, ref = load(SID), load(PHASE)
    n = len(data)
    metrics = [json.loads(line) for line in (SID.parent / 'logs/training_metrics.jsonl').read_text().splitlines() if line]
    triples = {v[:3] for v in data}
    levels = []
    for i in range(4):
        u = len({v[i] for v in data})
        levels.append({'level': i + 1, 'unique': u, 'collision': 1 - u / n})
    occ = {}
    for i, name in enumerate(('l1', 'l2', 'l3'), 1):
        c = Counter(v[i-1] for v in data)
        occ[name + '_unique'] = len(c); occ[name + '_max_bucket'] = max(c.values())
    g2 = {
        'L1': jac({v[0] for v in data}, {v[0] for v in ref}),
        'L2': jac({v[:2] for v in data}, {v[:2] for v in ref}),
        'L3': jac({v[:3] for v in data}, {v[:3] for v in ref}),
    }
    out = {
        'schema': 'genrec.issue1170.stage2_metrics/1',
        'issue': 1170, 'arm': 'TIGER_2018_graphrecip_v62_prefanchor_rq',
        'run_id': 'stage2_3727f119348042f7bfb443bf51dbb9a2',
        'sid_path': str(SID), 'sid_sha256': hashlib.sha256(SID.read_bytes()).hexdigest(),
        'phase1_sid': str(PHASE), 'phase1_sid_sha256': hashlib.sha256(PHASE.read_bytes()).hexdigest(),
        'items': n, 'pairs': 131837,
        'stage2_protocol': {
            'world_size': 1, 'batch_size_per_rank': 1024, 'global_batch_size': 4096,
            'grad_accum': 4, 'epochs': 1000, 'seed': 42, 'last_epoch': 1000,
            'single_card': True, 'final_collision': 1 - len(triples) / n,
        },
        'l1_distinct': len({v[0] for v in data}),
        'distinct_l2_prefixes': len({v[:2] for v in data}),
        'distinct_trigrams': len(triples),
        'distinct_full': len(set(data)),
        'l3_collision': 1 - len(triples) / n,
        'l4_collision': 1 - len(set(data)) / n,
        'levels': levels, 'occupancy': occ,
        'entropy_bits': {
            'L1': entropy([v[0] for v in data]), 'L2': entropy([v[:2] for v in data]),
            'L3': entropy([v[:3] for v in data]), 'L4': entropy(data),
        },
        'g2_jaccard': g2,
        'g2_expected_l1_l2_one': bool(abs(g2['L1'] - 1.0) < 1e-15 and abs(g2['L2'] - 1.0) < 1e-15),
        'final_metrics': metrics[-1],
        'training': True, 'stage3': False,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / (out['sid_sha256'] + '.json')
    target.write_text(json.dumps(out, indent=2) + '\n')
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({'sid_sha256': out['sid_sha256'], 'l3_collision': out['l3_collision'],
                      'levels': levels, 'g2': g2, 'occupancy': occ}, indent=2))

if __name__ == '__main__':
    main()
