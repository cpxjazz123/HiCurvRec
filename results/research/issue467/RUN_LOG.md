# Issue #467 run log

- 2026-12-02: read the Issue; mode `FROZEN` (code acceptance only; no training,
  analysis or report task).
- Queue: the existing graph candidates remain queued; no concurrent training.
- Baseline: `stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq`, copied file-by-file
  to `stage2_RQ-VAE/TIGER_2018_graphprom_rq`; hashes/diff in `BASELINE.json` and
  `CANDIDATE_DIFF.patch`.

## Implemented

- `graphprom.py`: hash-bound graph loader, prominence, tau/truss comparison,
  degree-label permutation, prombar/degree replacement, detached L3 bias.
- `model/layers.py`: L3-only public-Sinkhorn statistics and assignment bias;
  `_indices` rule unchanged; L1/L2 receive no bias.
- `model/model.py`: `item_ids` plumbing and `set_prom_prior`/`clear_prom_prior`.
- `train_rqvae.py`: `PROM_ETA=0.01`, item ids in training/eval, unbiased export
  after clearing, export assertions, separate `biased_*` fields.
- `scripts/prom_stats.py`, `scripts/prombar_control.py`, `scripts/ddp_smoke.py`,
  `tests/test_graphprom.py`.

## Evidence

- `prom_stats.json`: 9,922 nodes; 9,882 valid; 40 masked; 9 isolated;
  prom vs degree Spearman `0.85957091`; vs tau `0.06570437`; vs truss
  `0.23973208`; every populated bucket except the all-zero degree-2 bucket has
  non-zero std; degree-label permutation 9,283/9,842 compared rows change,
  mean |Δ| `0.47385`, max `26.0878`.
- `prombar_control.json`: 9,892 rows; max |Δ| `47.695904`, mean `23.084999`,
  Pearson `0.683085`.
- Tests: `pytest.txt`, `37 passed`.
- Four-rank gloo: `ddp_smoke.txt`, `DDP_OK world=4 loss=0.03789141`.

## Not run

No Stage2/Stage3 training, replay, SID export, Stage3 score read or baseline
retraining.

Commit: `eeca7b81b270ff81d0d77c03c5af63c3828ccb78`.
