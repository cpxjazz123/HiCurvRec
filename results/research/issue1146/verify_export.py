"""Issue #1146: strict equivalence and row/target alignment for the top-20 export."""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path

ROOT = Path('/fs04/ar57/wenyu/GeneRec')
OUT = Path(__file__).resolve().parent
DUMP = OUT / 'export/candidate_dump.jsonl'
REF = ROOT / 'results/stage3_T5Train/TIGER_2018_graphrecip_k64_base_rq/logs/Amazon_2018_Instruments/Dec-10-2026_05-53-27/predictions/rank0.jsonl'
RUN = ROOT / 'results/research/issue1146/export/logs/Amazon_2018_Instruments/Dec-13-2026_20-31-39'
TEST = RUN / 'test_final.json'
SID_SHA = '221404d6e4e086514173318cd3c78032fca3df120a3b2c793624f30e5df792e0'
CKPT_SHA = 'e9d01a7fdb7b8ff3827b93732e0982a273caf9f67d6351410bf9a9627518786b'
FULL = 2136


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    refs = [json.loads(x) for x in REF.read_text().splitlines() if x.strip()]
    rows = [json.loads(x) for x in DUMP.read_text().splitlines() if x.strip()]
    errors = []
    if len(refs) != 24772 or len(rows) != 24772:
        errors.append(f'row counts ref={len(refs)} dump={len(rows)}')
    hits10 = hits20 = hits10_beam = hits20_beam = 0
    fallback = 0
    for i, (ref, row) in enumerate(zip(refs, rows)):
        if int(row['global_row']) != int(ref['global_row']) or int(row['global_row']) != i:
            errors.append(f'global_row mismatch at {i}: dump={row["global_row"]} ref={ref["global_row"]}')
            break
        if int(row['target_item']) != int(ref['target_item']):
            errors.append(f'target_item mismatch at {i}: dump={row["target_item"]} ref={ref["target_item"]}')
            break
        top = [int(c['item']) for c in row['topk']]
        if len(top) != 20:
            errors.append(f'query {i} has {len(top)} candidates')
            break
        if None in [c.get('score') for c in row['topk']]:
            fallback += 1
        target = int(row['target_item'])
        in10 = target in top[:10]
        in20 = target in top[:20]
        hits10 += int(in10)
        hits20 += int(in20)
        real = [int(c['item']) for c in row['topk'] if c.get('score') is not None]
        hits10_beam += int(target in real[:10])
        hits20_beam += int(target in real[:20])
    if not errors and hits10 != FULL:
        errors.append(f'hits@10={hits10} != {FULL}')
    test = json.loads(TEST.read_text())
    if test.get('sid_sha256') != SID_SHA:
        errors.append('sid_sha256 mismatch')
    if test.get('stage3_checkpoint_sha256') != CKPT_SHA:
        errors.append('stage3_checkpoint_sha256 mismatch')
    if test.get('n_eval') != 24772:
        errors.append('n_eval mismatch')
    if abs(float(test['test_recall@10']) - FULL / 24772) > 1e-15:
        errors.append('test_final recall@10 != 2136/24772')
    result = {
        'schema': 'genrec.issue1146.export_check/1',
        'candidate_dump': str(DUMP),
        'candidate_dump_sha256': sha(DUMP),
        'n_eval': len(rows),
        'beam_size': 20,
        'hits@10': hits10,
        'hits@20': hits20,
        'headroom': hits20 - hits10,
        'beam_only': {'hits@10': hits10_beam, 'hits@20': hits20_beam, 'headroom': hits20_beam - hits10_beam},
        'recall@10': hits10 / len(rows),
        'recall@20': hits20 / len(rows),
        'rows_with_fallback_null_score': fallback,
        'sid_sha256': test.get('sid_sha256'),
        'stage3_checkpoint_sha256': test.get('stage3_checkpoint_sha256'),
        'test_final': str(TEST),
        'test_final_sha256': sha(TEST),
        'errors': errors,
        'status': 'PASS' if not errors else 'FAIL',
    }
    (OUT / 'EXPORT_CHECK.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    return 0 if not errors else 1


if __name__ == '__main__':
    raise SystemExit(main())
