from __future__ import annotations
import json
from pathlib import Path
import numpy as np
ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'tools/research/stage2/contract.py').is_file())
RUNS = {'stage3_analysis.json': 'TIGER_2018_graphwedge_compscaledricci_v2_rq',
        'stage3_analysis_m3.json': 'TIGER_2018_graphm3_compscaledricci_v2_rq'}
def main():
    for name, arm in RUNS.items():
        out = ROOT / 'results/research/issue593' / name
        d = json.loads(out.read_text())
        gen = ROOT / d['candidate']
        with np.load(gen / 'decode_trace.npz', allow_pickle=True) as z:
            l1 = np.asarray(z['L1_survived']) > 0
            l2 = np.asarray(z['L2_survived']) > 0
            l3 = np.asarray(z['L3_survived']) > 0
            sf = np.asarray(z['sid_in_final']) > 0
            hit = np.asarray(z['hit']) > 0
        first = {'L1': int((~l1).sum()), 'L2': int((l1 & ~l2).sum()),
                 'L3': int((l1 & l2 & ~l3).sum()), 'hit': int(hit.sum()), 'n': int(l1.size)}
        first['full'] = int(first['n'] - first['hit'] - first['L1'] - first['L2'] - first['L3'])
        d['first_failure'] = first
        d['conditional'] = {'L2|L1': float(l2.sum() / l1.sum()),
                            'L3|L2': float(l3.sum() / l2.sum()),
                            'full|L3': float((first['n'] - first['hit'] - first['L1'] - first['L2'] - first['L3']) / l3.sum()) if l3.sum() else 0.0,
                            'sid_in_final|L3': float(sf.sum() / l3.sum())}
        out.write_text(json.dumps(d, indent=2) + '\n')
        print(name, first, d['conditional'])
if __name__ == '__main__': main()
