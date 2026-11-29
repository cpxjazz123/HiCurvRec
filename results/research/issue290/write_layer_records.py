"""Issue #290 §63/§94: the per-arm layered metric records for the ten checkpoint-bound SIDs."""
import hashlib, json
from pathlib import Path

REPO = Path('/fs04/ar57/wenyu/GeneRec')
EVAL = json.loads((REPO / 'results/research/issue290/EVAL_290.json').read_text())

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

valid = REPO / 'results/stage0_build_parquet/valid.parquet'
train = REPO / 'results/stage0_build_parquet/train.parquet'
written = []
for row in EVAL['rows']:
    if row.get('P') is None:
        continue
    sid = REPO / row['sid_path']
    arm = sid.parent.parent.name
    d = row['diagnostics']
    record = {
        'schema': 'genrec.stage2.layer_metrics/1',
        'issue': 290,
        'candidate': arm,
        'arm': arm,
        'sid_path': str(sid.relative_to(REPO)),
        'sid_sha256': sha(sid),
        'training_input': str(train.relative_to(REPO)),
        'training_input_sha256': sha(train),
        'validation_input': str(valid.relative_to(REPO)),
        'validation_input_sha256': sha(valid),
        'evaluator': 'tools/issue252/layer_metrics.py (the frozen #277 evaluator)',
        'methodology': {
            'scope': 'recommendation valid last-history-to-target; exact legal uniform catalogue negatives',
            'L3': 'first three semantic codes; the fourth collision-extension token ignored',
            'collision': 'item-weighted share of repeated three-token SIDs',
            'refinement': 'item-weighted mean log2(size of L2 bucket / size of L3 bucket)',
        },
        'metrics': {
            'valid_l1_positive_hit_rate': row['P'],
            'valid_l1_negative_hit_rate': row['N'],
            'valid_l1_hard_er': row['hard_er'],
            'level2_distinct_prefixes': d['distinct_l2_prefixes'],
            'level3_distinct_triples': d['distinct_l3_triples'],
            'l3_collision': row['C'],
            'l3_refinement_gain_bits': d['l3_refinement_gain_bits'],
            'conditional_log_enrichment_bits': d['conditional_log_enrichment_bits'],
            'conditional_prefix_survival_difference': d['conditional_prefix_survival_difference'],
            'codebook_occupancy': d['codebook_occupancy'],
            'prefix_entropy_bits': d['prefix_entropy_bits'],
            'effective_rows': d['effective_rows'],
        },
        'thresholds_issue290': EVAL['thresholds'],
    }
    target = REPO / 'results/stage2_RQ-VAE' / arm / 'stage2_metrics' / (record['sid_sha256'] + '.json')
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        continue
    target.write_text(json.dumps(record, indent=1) + '\n')
    written.append(str(target.relative_to(REPO)))
print(len(written), 'written')
for w in written:
    print(w)
