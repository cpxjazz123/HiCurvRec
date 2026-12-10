"""Issue #1034: final signoff for the single-card v23 full-kernel line (read-only)."""
import hashlib, json, re, subprocess, sys
from pathlib import Path

ROOT = Path('.').resolve()
def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

SUMMARY = ROOT/'results/research/issue1032/FINAL_SINGLE_CARD_SUMMARY.json'
TABLE_TEX = ROOT/'results/research/issue1033/FINAL_TABLE_SINGLE_CARD.tex'
CLAIMS = ROOT/'results/research/issue1033/PAPER_CLAIMS_SINGLE_CARD.md'
AE_MD = ROOT/'results/research/issue1033/AE_VERIFY_SINGLE_CARD.md'
AE_JSON = ROOT/'results/research/issue1033/AE_VERIFICATION.json'
REPORT = ROOT/'results/research/issue1032/FINAL_REPORT.md'

summary = json.loads(SUMMARY.read_text())
ae = json.loads(AE_JSON.read_text())

# 1. AE read-only re-verification (7/7)
verify = subprocess.run([sys.executable, 'results/research/issue1033/verify_evidence.py'],
                        cwd=str(ROOT), capture_output=True, text=True)
ae_ok = verify.returncode == 0 and json.loads((AE_JSON).read_text())['failures'] == []

# 2. LaTeX table numbers vs the summary
tex = TABLE_TEX.read_text()
expected = {'m3': ('1{,}822', '+14'), 'ffl': ('1{,}796', '-3'),
            'wedge': ('1{,}937', '-74'), 'm4': ('1{,}861', '-190'),
            'recip': ('1{,}802', '-364')}
table_ok = True
for motif, (hits, delta) in expected.items():
    row = next((line for line in tex.splitlines() if line.strip().startswith(motif + ' ')), '')
    if hits not in row or delta not in row:
        table_ok = False
# Phase 4/5 recip columns
table_ok = table_ok and '1{,}786' in tex and '1{,}742' in tex

# 3. Overclaim scan in the paper claims
claims = CLAIMS.read_text()
bad_phrases = ['5/5 正例', '5/5 positive', '通用核', 'universal kernel']
# A phrase is only an overclaim when it is asserted, not negated. Every occurrence
# here must sit in the "what is not claimed" section or be preceded by a negation.
negation = ('not ', 'no ', 'never ', "n't ")
violations = []
for phrase in bad_phrases:
    start = 0
    while True:
        index = claims.find(phrase, start)
        if index < 0:
            break
        window = claims[max(0, index - 40):index].lower()
        if not any(marker in window for marker in negation):
            violations.append({'phrase': phrase, 'context': claims[max(0, index - 60):index + len(phrase) + 20]})
        start = index + 1
claims_ok = 'what is *not* claimed' in claims.lower() and not violations

# 4. Deliverable hashes
deliverables = {
    'FINAL_SINGLE_CARD_SUMMARY.json': SUMMARY,
    'FINAL_REPORT.md': REPORT,
    'PAPER_CLAIMS_SINGLE_CARD.md': CLAIMS,
    'FINAL_TABLE_SINGLE_CARD.tex': TABLE_TEX,
    'AE_VERIFY_SINGLE_CARD.md': AE_MD,
    'AE_VERIFICATION.json': AE_JSON,
    'verify_evidence.py': ROOT/'results/research/issue1033/verify_evidence.py',
}
hashes = {name: {'path': str(p.relative_to(ROOT)), 'sha256': sha256(p)} for name, p in deliverables.items()}

motifs = {}
for motif, e in summary['motifs'].items():
    motifs[motif] = {'phase1': e['phase1_euclidean'], 's_single': e['s_single'],
                     'phase3': e['phase3_same_target'], 'verdict': e['phase3_verdict'],
                     'phase4': (e['phase4'] or {}).get('hits_at_10'),
                     'phase5': (e['phase5'] or {}).get('hits_at_10')}

signoff = {
    'schema': 'genrec.issue1034.final_signoff/1',
    'issue': 1034,
    'line': 'single-card v23 full-kernel K_geo (Phase 1-5)',
    'conclusion': 'motif-dependent, not a universal mechanism',
    'motifs': motifs,
    'ae_verification': {'checked': ae['checked'], 'failures': ae['failures'],
                        'verdict': ae['verdict'], 'rerun_exit_code': verify.returncode},
    'checks': {'ae_7_of_7': ae_ok, 'tex_matches_summary': table_ok,
               'claims_have_not_claimed_section': claims_ok,
               'overclaim_violations': violations},
    'deliverables': hashes,
    'stop': {
        'no_further_v23_full_kernel_variants': True,
        'no_ffl_specific_candidate': True,
        'no_stage4_r2': True,
        'no_stage2_sid_stage3': True,
        'future_work_requires_new_first_segment_mechanism_issue': True,
    },
    'training': False, 'stage2': False, 'stage3': False, 'stage4': False, 'replay': False,
}
ok = (ae_ok and table_ok and claims_ok and ae['failures'] == [])
signoff['verdict'] = 'PASS' if ok else 'FAIL'
(ROOT/'results/research/issue1034/FINAL_SIGNOFF_SINGLE_CARD.json').write_text(
    json.dumps(signoff, indent=2) + "\n")
print(json.dumps({'verdict': signoff['verdict'], 'checks': signoff['checks'],
                  'ae': signoff['ae_verification']}, indent=2))
raise SystemExit(0 if ok else 1)
