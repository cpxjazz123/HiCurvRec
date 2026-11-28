"""Issue #290: precompute the ratio-keyed curvature selections (the same cache the trainer reads)."""
import sys
from pathlib import Path
import pandas as pd
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'stage2_RQ-VAE' / '_archive' / 'TIGER_r48c10a_rq'))
from curvature_pairs import curvature_guided_pairs
frame = pd.read_parquet(REPO / 'results/stage0_build_parquet/train.parquet')
cache = REPO / 'results/research/issue290/selection_cache'
for ratio in (0.5, 0.75, 1.0):
    pairs, man = curvature_guided_pairs(frame, ratio, cache_dir=cache)
    print(ratio, man['replaced'], man['fallback'], man['actual_ratio'], flush=True)
