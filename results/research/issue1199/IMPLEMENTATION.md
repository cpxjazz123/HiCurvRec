# Issue #1199 implementation

## Files changed

- `stage2_RQ-VAE/TIGER_2018_graphm4_bffallback_rq/balanced_fallback.py`
  - row-order-preserving temporal split; global support/evaluation disjointness;
  - `construction_graph()` from early rows only;
  - positive-support filter retained in `build_groups`.
- `stage2_RQ-VAE/TIGER_2018_graphm4_bffallback_rq/build_issue1196.py`
  - regenerates group graphs and targets from the construction-only graph;
  - filters evaluation edges already present in the construction graph.
- `stage2_RQ-VAE/TIGER_2018_graphm4_bffallback_rq/tests/test_balanced_fallback.py`
  - non-empty matching backfill and zero-support rejection;
  - row-order and construction-graph leakage tests;
  - host-only `skipif` and positive-k receipt test.
- `stage2_RQ-VAE/TIGER_2018_fulldiff_rq/tests/test_fulldiff.py`
  - `skipif` moved from module scope to the host product test.
- `stage2_RQ-VAE/TIGER_2018_fulldiff_rq/train_rqvae.py`
  - mechanism label corrected to `whole_graph_diffusion_coordinate`.

## Corrected artifacts

`results/research/issue1196/groups_stats.json` and `groups.json` are rebuilt
from the construction-only graph.  The group graphs and targets are regenerated
by `build_issue1196.py`; `group3_coords.npz` is re-pinned in `bftarget.py`.

No model source, model configuration, or codebook size changed.
