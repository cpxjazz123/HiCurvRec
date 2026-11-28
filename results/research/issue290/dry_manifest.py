"""Issue #290 C9/C15: the real-frame sampling manifest at every planned ratio (no training)."""
import json, sys
from pathlib import Path
import pandas as pd
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'stage2_RQ-VAE' / 'TIGER_r48c10_rq'))
from curvature_pairs import curvature_guided_pairs, CurvatureIndex

frame = pd.read_parquet(REPO / 'results/stage0_build_parquet/train.parquet')
index = CurvatureIndex(REPO)
out = {'schema': 'genrec.issue290.sampling_manifest/1', 'pairs_total': None, 'ratios': {}}
for ratio in (0.0, 0.10, 0.25, 0.50, 0.75, 1.00):
    pairs, manifest = curvature_guided_pairs(frame, ratio, index=index)
    out['pairs_total'] = int(pairs.shape[0])
    out['ratios'][f'{ratio:.2f}'] = manifest
    print(ratio, manifest, flush=True)
(REPO / 'results/research/issue290/SAMPLING_MANIFEST.json').write_text(json.dumps(out, indent=1) + '\n')
