"""Issue #288: the L2/L3 collision decomposition and the validation-anchor distribution.

For each frozen export: the L1 bucket size distribution *of the validation anchors* (the #277 rows'
last-history items), the in-bucket L2/L3 refinement (the distinct (L2,L3) pairs per L1 bucket) and
the collision's decomposition into "the L1 bucket size" x "the in-bucket refinement".
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, '.')
from tools.issue252.final_evaluation import load_sid

REPO = Path('.').resolve()
OUT = REPO / 'results/research/issue288'
VALID = REPO / 'results/stage0_build_parquet/valid.parquet'
NODES = 24587
SIDS = {
    'TIGER': REPO / 'results/stage2_RQ-VAE/TIGER_RQ-VAE/item_sids.json',
    'R2': REPO / 'results/stage2_RQ-VAE/_runs/stage2_58090127b9954c6e856b2cbf90b1b440/TIGER_pairrank_enc_rq/result/item_sids.json',
    'R3': REPO / 'results/stage2_RQ-VAE/_runs/stage2_6fe2faf7fc204330b129dfa4900ae641/TIGER_pairrank_cover_rq/result/item_sids.json',
    'r1_287': REPO / 'results/stage2_RQ-VAE/_runs/stage2_c85aa9d946324638b87e74571f5026c4/TIGER_l1_pairrank_rq/result/item_sids.json',
    'R01_288': REPO / 'results/stage2_RQ-VAE/_runs/stage2_8b87d02e2dba46338495e26cf9917cc4/TIGER_sameanchor_finalq_rq/result/item_sids.json',
}


def main() -> None:
    examples = pq.read_table(VALID, columns=['history', 'seen_history', 'target']).to_pylist()
    anchors = np.unique(np.asarray([int(e['history'][-1]) for e in examples if e.get('history')], dtype=np.int64))
    report = {'schema': 'genrec.issue288.l23/1', 'anchors': int(anchors.size), 'exports': {}}
    for name, path in SIDS.items():
        if not path.is_file():
            report['exports'][name] = {'status': 'missing'}
            continue
        rows = load_sid(path, NODES, (256, 256, 256))
        l1 = rows[:, 0]; l23 = rows[:, 1] * 256 + rows[:, 2]
        sizes = np.array(list(Counter(l1.tolist())[c] for c in l1.tolist()), dtype=np.int64)
        # the in-bucket refinement: the distinct (L2,L3) pairs per L1 bucket versus the bucket size
        by_l1: dict[int, list[int]] = {}
        for item, code in enumerate(l1.tolist()):
            by_l1.setdefault(int(code), []).append(int(item))
        refine = []
        for code, members in by_l1.items():
            if len(members) < 2:
                continue
            distinct = len({int(l23[m]) for m in members})
            refine.append((len(members), distinct))
        refine = np.asarray(refine, dtype=np.float64)
        # the collision attribution: the duplicate (L1,L2,L3) triples concentrated in the buckets
        triple = l1.astype(np.int64) * 65536 + l23.astype(np.int64)
        counts3 = Counter(triple.tolist())
        dup_members = sum(1 for c in counts3.values() if c > 1 for _ in range(1))
        collision = 1.0 - len(counts3) / len(triple)
        anchor_sizes = sizes[anchors]
        report['exports'][name] = {
            'C': round(collision, 6),
            'l1_buckets': int(len(by_l1)),
            'bucket_size_mean': round(float(sizes.mean()), 3),
            'bucket_size_max': int(sizes.max()),
            'anchor_bucket_size_mean': round(float(anchor_sizes.mean()), 3),
            'anchor_bucket_size_median': float(np.median(anchor_sizes)),
            'anchor_bucket_size_max': int(anchor_sizes.max()),
            'in_bucket_refinement_mean': round(float((refine[:, 1] / refine[:, 0]).mean()), 4) if len(refine) else None,
            'in_bucket_refinement_large_median': round(float(np.median(
                (refine[refine[:, 0] >= np.quantile(refine[:, 0], 0.9), 1] /
                 refine[refine[:, 0] >= np.quantile(refine[:, 0], 0.9), 0]))), 4) if len(refine) else None,
            'triples': int(len(counts3)),
            'duplicate_triples': int(sum(1 for c in counts3.values() if c > 1)),
        }
        print(name, report['exports'][name], flush=True)
    (OUT / 'L23_DATA.json').write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
