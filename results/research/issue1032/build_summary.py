"""Issue #1032: freeze the single-card conclusions from archived evidence (no recompute)."""
import hashlib, json
from pathlib import Path

ROOT = Path('.').resolve()
P3 = json.loads((ROOT/'results/research/issue1019/PHASE3_RESULTS.json').read_text())
P4 = json.loads((ROOT/'results/research/issue1029/PHASE4_RESULTS.json').read_text())
P5 = json.loads((ROOT/'results/research/issue1031/PHASE5_RESULTS.json').read_text())

def sha(rel):
    p = ROOT/rel
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None

motifs = {}
for motif in ('m3','ffl','wedge','m4','recip'):
    m3 = P3['motifs'][motif]
    entry = {
        'phase1_euclidean': m3['phase1'],
        's_single': m3['s_single'],
        'phase3_same_target': m3['hits_at_10'],
        'phase3_verdict': m3['verdict'],
        'phase3_r10': m3['hit_rate'],
        'phase3_r5': m3['r5'],
        'phase3_ndcg10': m3['ndcg10'],
        'phase3_layer_hits': m3['layer_hits'],
        'phase3_sid_sha256': m3['sid_sha256'],
        'phase3_test_final': m3['stage3']['test_final'],
        'phase3_test_final_sha256': m3['stage3'].get('test_final_sha256'),
        'phase4': None,
        'phase5': None,
    }
    if motif in P4['motifs']:
        p4 = P4['motifs'][motif]
        entry['phase4'] = {'hits_at_10': p4['hits_at_10'], 'verdict': p4['verdict'],
                           'test_final': p4['test_final'],
                           'test_final_sha256': p4.get('test_final_sha256')}
    if motif in P5['motifs']:
        p5 = P5['motifs'][motif]
        entry['phase5'] = {'hits_at_10': p5['hits_at_10'], 'verdict': p5['verdict'],
                           'test_final': p5['test_final'],
                           'test_final_sha256': p5.get('test_final_sha256'),
                           'degen_dim': p5.get('degen_dim'),
                           'degen_energy_fraction': p5.get('degen_energy_fraction'),
                           'separated_dim': p5.get('separated_dim')}
    motifs[motif] = entry

summary = {
    'schema': 'genrec.issue1032.final_single_card_summary/1',
    'issue': 1032,
    'scope': 'Phase 1-5 single-card conclusion freeze (no training, no recompute)',
    'protocol': {
        'card_count': 1,
        'stage2': {'epochs': 1000, 'micro_batch': 1024, 'accumulation': 4, 'global_batch': 4096, 'seed': 42},
        'stage3': {'epochs': 150, 'per_rank_batch': 1024, 'seed': 42, 'beam': 20,
                   'count_only': True, 'stage4': False, 'r2': False, 'replay': False},
        'determinism_gate': 'Stage2 2x10-epoch and Stage3 2x2-epoch before each formal run',
        'multi_seed': False,
    },
    'phase_roles': {
        'phase1': 'Euclidean baseline (frozen)',
        'phase2': 'v23 target lineage confounded; not used for mechanism conclusions',
        'phase3': 'same-target clean comparison (the mechanism evidence)',
        'phase4': 'top-8 spectral split; stopped at recip (1,786 vs 2,136)',
        'phase5': 'degenerate-subspace protection; stopped at recip (1,742 vs 2,136)',
    },
    'motifs': motifs,
    'verdict': {
        'm3': 'POSITIVE (+44 vs S_single)',
        'ffl': 'PARTIAL (+27 vs Phase 1, 3 short of S_single; not promoted)',
        'wedge': 'NEGATIVE (-44 vs Phase 1)',
        'm4': 'NEGATIVE (-160 vs Phase 1)',
        'recip': 'NEGATIVE (-334 vs Phase 1; Phase 4 -350; Phase 5 -394)',
    },
    'conclusion': 'v23 full-kernel K_geo is motif-dependent, not a universal mechanism. '
                  'm3 is positive, ffl is partial, wedge/m4/recip are negative.',
    'stop_rule': 'No further variants of the v23 full kernel. Any future attempt must be a '
                 'new first-segment mechanism implementation with a different hypothesis.',
    'sources': {
        'phase3': {'path': 'results/research/issue1019/PHASE3_RESULTS.json',
                   'sha256': sha('results/research/issue1019/PHASE3_RESULTS.json')},
        'phase4': {'path': 'results/research/issue1029/PHASE4_RESULTS.json',
                   'sha256': sha('results/research/issue1029/PHASE4_RESULTS.json')},
        'phase5': {'path': 'results/research/issue1031/PHASE5_RESULTS.json',
                   'sha256': sha('results/research/issue1031/PHASE5_RESULTS.json')},
        'phase5_diagnosis': {'path': 'results/research/issue1030/DIAGNOSIS.md',
                             'sha256': sha('results/research/issue1030/DIAGNOSIS.md')},
    },
}
(ROOT/'results/research/issue1032/FINAL_SINGLE_CARD_SUMMARY.json').write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps({k: (v['phase3_same_target'], v['phase3_verdict']) for k, v in motifs.items()}, indent=2))
