"""Issue #1146: normalize the trainer's top-20 capture into the frozen candidate-dump schema."""
from __future__ import annotations
import hashlib, json
from pathlib import Path

ROOT = Path('/fs04/ar57/wenyu/GeneRec')
OUT = Path(__file__).resolve().parent
CAPTURE = ROOT / 'results/research/issue1146/export/logs/Amazon_2018_Instruments/Dec-13-2026_20-31-39/candidate_capture/rank0.jsonl'
DUMP = OUT / 'export/candidate_dump.jsonl'


def normalize_row(row: dict) -> dict:
    topk = [{'item': int(c['item']), 'score': (None if c.get('score') is None else float(c['score']))} for c in row['candidates']]
    if len(topk) != 20:
        raise ValueError(f"row {row['global_row']} has {len(topk)} candidates")
    return {
        'schema': 'genrec.issue1146.candidate_dump/1',
        'global_row': int(row['global_row']),
        'target_item': int(row['target_item']),
        'query_item': int(row['query_item']),
        'topk': topk,
    }


def main() -> None:
    n = 0
    with CAPTURE.open() as src, DUMP.open('w') as dst:
        for line in src:
            out = normalize_row(json.loads(line))
            dst.write(json.dumps(out, separators=(',', ':')) + '\n')
            n += 1
    h = hashlib.sha256(DUMP.read_bytes()).hexdigest()
    print(json.dumps({'n': n, 'candidate_dump': str(DUMP), 'candidate_dump_sha256': h}, indent=2))


if __name__ == '__main__':
    main()
