"""Issue #1146: run the frozen ceiling precheck against the verified top-20 dump."""
from __future__ import annotations
import hashlib, importlib.util, json
from pathlib import Path

ROOT = Path('/fs04/ar57/wenyu/GeneRec')
OUT = Path(__file__).resolve().parent
CONTRACT = ROOT / 'results/research/issue1145/CONTRACT.json'
AUTH = OUT / 'AUTHORIZATION.json'
DUMP = OUT / 'export/candidate_dump.jsonl'


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    spec = importlib.util.spec_from_file_location('ceiling', ROOT / 'results/research/issue1145/ceiling_precheck.py')
    ceiling_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ceiling_mod)
    contract = json.loads(CONTRACT.read_text())
    auth = json.loads(AUTH.read_text())
    if auth.get('status') != 'GRANTED':
        raise SystemExit('authorization is not GRANTED')
    rows = [json.loads(line) for line in DUMP.read_text().splitlines() if line.strip()]
    ceiling = ceiling_mod.compute_ceiling(rows, n_eval=contract['ceiling_precheck']['query_count'])
    # The trainer fills unused beam slots with deterministic fallback items whose
    # score is null.  They are not beam candidates, so gate the ceiling on the
    # genuine beam slots only; the raw count is retained for transparency.
    hits10_beam = hits20_beam = headroom_beam = 0
    for row in rows:
        target = int(row['target_item'])
        real = [int(c['item']) for c in row['topk'] if c.get('score') is not None]
        in10 = target in real[:10]
        in20 = target in real[:20]
        hits10_beam += int(in10)
        hits20_beam += int(in20)
        headroom_beam += int(in20 and not in10)
    ceiling['beam_only'] = {
        'hits@10': hits10_beam, 'hits@20': hits20_beam,
        'headroom': headroom_beam,
    }
    ceiling['candidate_dump'] = str(DUMP)
    ceiling['candidate_dump_sha256'] = sha(DUMP)
    ceiling['sid_sha256'] = contract['frozen']['phase1_sid']['sha256']
    ceiling['stage3_checkpoint_sha256'] = contract['frozen']['phase1_stage3']['checkpoint_sha256']
    ceiling['gate'] = {
        'headroom_ge_300': headroom_beam >= contract['ceiling_precheck']['min_headroom_hits'],
        'hits20_gt_2136': hits20_beam > contract['ceiling_precheck']['min_hits_at_20_exclusive'],
    }
    ceiling['authorized_for_rerank'] = all(ceiling['gate'].values())
    ceiling['conclusion'] = 'CEILING_PASS' if ceiling['authorized_for_rerank'] else 'CEILING_FAILED_CLOSE_CURVATURE'
    ceiling['schema'] = 'genrec.issue1146.ceiling/1'
    (OUT / 'CEILING.json').write_text(json.dumps(ceiling, indent=2) + '\n')
    print(json.dumps(ceiling, indent=2))
    return 0 if ceiling['authorized_for_rerank'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
