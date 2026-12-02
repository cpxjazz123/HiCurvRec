# Issue #466 run log

- 2026-12-02: read the Issue; mode `FROZEN` (code acceptance only; no analysis,
  training or report task).
- Queue: four graph candidates are implemented but have no Stage2; this
  candidate is not trained and must not run concurrently with them.
- Baseline: `stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq` at
  `eb618fcc0a3bb615437b0b4804f6022cab953b5f`, copied file-by-file to
  `stage2_RQ-VAE/TIGER_2018_graphtruss_rq`.
- Hashes and actual diff: `BASELINE.json`, `CANDIDATE_DIFF.patch`.

## Implemented

- `graphtruss.py`: hash-bound undirected loader, edge support, truss,
  tau comparison, edge-support permutation control, degree-replacement
  control, detached item×code `truss_bias`.
- `model/layers.py`: L2-only public-Sinkhorn statistics and assignment bias;
  `_indices` hard rule unchanged; L1/L3 receive no bias.
- `model/model.py`: `item_ids` plumbing and `set_truss_prior`/`clear_truss_prior`.
- `train_rqvae.py`: graph identity checks, `TRUSS_ETA=0.01`, item ids in
  training/eval, unbiased export after `clear_truss_prior()`, export consistency
  assertion before writes, separate `biased_*` diagnostics.
- `scripts/truss_stats.py`, `scripts/trussbar_control.py`,
  `scripts/ddp_smoke.py`, `tests/test_graphtruss.py`.

## Evidence

- Graph: `truss_stats.json`: 9,922 nodes, 9,882 valid, 40 masked, 9 isolated;
  truss-vs-degree Spearman `0.41413104730520517`; truss-vs-tau Spearman
  `0.9312293850581871`; every populated degree bucket has non-zero std.
- Edge-support permutation: 9,771/9,882 rows change; mean |Δ| `2.756251`,
  p95 `9.0`, max `101.0`; role Spearman `-0.157269`.
- Degree replacement of L2 `trussbar`: rows 9,892; max |Δ| `41.399479`,
  mean |Δ| `23.056715`, Pearson `0.287192`.
- Tests: `pytest.txt`, `37 passed`.
- Four-rank gloo: `ddp_smoke.txt`, `DDP_OK world=4 loss=0.03788626`.

## Not run

No Stage2/Stage3 training, no replay, no SID export, no Stage3 score read and
no baseline retraining.

Commit: `4a383616c145bb94e1d875156ed5e3503db53be7`.
