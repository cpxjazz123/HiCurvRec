"""Layered SID metrics for PRQ-KMeans (read-only, before Stage3 score reads)."""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

REPO = Path('.').resolve()
sys.path.insert(0, str(REPO))
from tools.issue252.layer_metrics import catalogue_metrics, validation_metrics

ARM = 'TIGER_2018_prq_rq'
sid_path = REPO / 'results' / 'stage2_RQ-VAE' / ARM / 'item_sids.json'
sid = json.loads(sid_path.read_text())
rows = np.asarray([[int(v) for v in sid[str(i)][:3]] for i in range(len(sid))], dtype=np.int64)
cat = catalogue_metrics(rows)
valid = REPO / 'results' / 'stage0_build_parquet_2018' / 'valid.parquet'
examples = pq.read_table(valid, columns=['history', 'seen_history', 'target']).to_pylist()
val = validation_metrics(rows, examples)
digest = hashlib.sha256(sid_path.read_bytes()).hexdigest()
record = {
    'schema': 'genrec.issue978.prq_layer_metrics/1',
    'arm': ARM,
    'sid': {'path': str(sid_path), 'sha256': digest},
    'train_input': str(REPO / 'results' / 'stage0_build_parquet_2018' / 'train.parquet'),
    'train_input_sha256': hashlib.sha256((REPO / 'results' / 'stage0_build_parquet_2018' / 'train.parquet').read_bytes()).hexdigest(),
    'valid_input': str(valid),
    'valid_input_sha256': hashlib.sha256(valid.read_bytes()).hexdigest(),
    'items': int(len(rows)),
    'pairs': int(len(examples)),
    'catalogue': cat,
    'validation': val,
    'l1_hard_er': val['l1_hard_er'],
    'l1_pos_prefix_hit': val['l1_positive_hit_rate'],
    'l1_neg_prefix_hit': val['l1_negative_hit_probability'],
    'l1_distinct': int(np.unique(rows[:, 0]).size),
    'distinct_l2_prefixes': cat['distinct_l2_prefixes'],
    'distinct_trigrams': cat['distinct_l3_triples'],
    'distinct_full': int(len(np.unique(rows, axis=0))),
    'l3_collision': cat['l3_collision'],
    'l4_collision': 0.0,
    'l3_refinement_gain_bits': cat['l3_refinement_gain_bits'],
    'conditional_g3_bits': None,
    'codebook_occupancy': cat['codebook_occupancy'],
    'read_stage3_scores': False,
}
out = sid_path.parent / 'stage2_metrics' / (digest + '.json')
out.parent.mkdir(parents=True, exist_ok=True)
if out.exists() and json.loads(out.read_text()) != record:
    raise SystemExit('refusing to overwrite a different record: %s' % out)
out.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
print(out)
print(json.dumps({k: record[k] for k in ('items','l1_hard_er','l3_collision','l4_collision','codebook_occupancy')}, indent=2))
