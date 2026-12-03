from __future__ import annotations
import json
from pathlib import Path
import numpy as np
ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'tools/research/stage2/contract.py').is_file())
RUNS = {'stage3_analysis.json': 'TIGER_2018_graphwedge_compscaledricci_v2_rq',
        'stage3_analysis_m3.json': 'TIGER_2018_graphm3_compscaledricci_v2_rq'}
def hits(gen):
    with np.load(gen / 'decode_trace.npz', allow_pickle=True) as z:
        return np.asarray(z['hit']) > 0
def main():
    for name, arm in RUNS.items():
        path = ROOT / 'results/research/issue593' / name
        d = json.loads(path.read_text())
        cand = hits(ROOT / d['candidate'])
        d['paired'] = {}
        for ref, rel in d['references'].items():
            other = hits(ROOT / rel)
            d['paired'][ref] = {'hits': int(cand.sum() - other.sum()),
                                'percentage_points': float((cand.mean() - other.mean()) * 100),
                                'candidate_only': int((cand & ~other).sum()),
                                'reference_only': int((~cand & other).sum())}
        path.write_text(json.dumps(d, indent=2) + '\n')
        print(name, json.dumps(d['paired'], indent=2))
if __name__ == '__main__': main()
