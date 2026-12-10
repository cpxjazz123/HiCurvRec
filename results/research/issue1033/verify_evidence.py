"""Issue #1033: read-only AE verifier for the single-card Phase 1-5 evidence."""
import hashlib, json, sys
from pathlib import Path

ROOT = Path('.').resolve()
SUMMARY = ROOT / 'results/research/issue1032/FINAL_SINGLE_CARD_SUMMARY.json'

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main() -> int:
    summary = json.loads(SUMMARY.read_text())
    failures = []
    rows = []
    for motif, entry in summary['motifs'].items():
        stage3 = entry['phase3_test_final']
        if not stage3:
            failures.append(f'{motif}/phase3: no archived test_final')
            continue
        phase_records = {'phase3': {'test_final': stage3,
                                    'test_final_sha256': entry['phase3_test_final_sha256'],
                                    'hits_at_10': entry['phase3_same_target']}}
        for phase in ('phase4', 'phase5'):
            if entry.get(phase):
                phase_records[phase] = entry[phase]
        for phase, record in phase_records.items():
            path = Path(record['test_final'])
            if not path.is_absolute():
                path = ROOT / path
            if not path.is_file():
                failures.append(f'{motif}/{phase}: missing {path}')
                continue
            actual = sha256(path)
            expected = record.get('test_final_sha256')
            if expected != actual:
                failures.append(f'{motif}/{phase}: sha mismatch {actual} != {expected}')
            test = json.loads(path.read_text())
            hits = round(test['test_recall@10'] * test['n_eval'])
            if hits != record['hits_at_10']:
                failures.append(f'{motif}/{phase}: hits {hits} != archived {record["hits_at_10"]}')
            if not test.get('stage3_count_only'):
                failures.append(f'{motif}/{phase}: not COUNT_ONLY')
            if test.get('predictions') is not None:
                failures.append(f'{motif}/{phase}: predictions present')
            if test.get('stage3_world_size') != 1:
                failures.append(f'{motif}/{phase}: world_size != 1')
            rows.append({'motif': motif, 'phase': phase, 'hits_at_10': hits,
                         'sha256': actual, 'path': str(path),
                         'test_final_sha256': expected})
    report = {'schema': 'genrec.issue1033.ae_verification/1',
              'summary': str(SUMMARY), 'summary_sha256': sha256(SUMMARY),
              'checked': len(rows), 'failures': failures, 'records': rows,
              'verdict': 'PASS' if not failures else 'FAIL'}
    out = ROOT / 'results/research/issue1033/AE_VERIFICATION.json'
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({'checked': len(rows), 'failures': failures, 'verdict': report['verdict']}, indent=2))
    return 0 if not failures else 1

if __name__ == '__main__':
    raise SystemExit(main())
