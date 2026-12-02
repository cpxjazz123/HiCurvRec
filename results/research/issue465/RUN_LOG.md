# Issue #465 run log

- 2026-12-02: read the Issue; mode `FROZEN` (the Issue explicitly says code
  acceptance only: no analysis, training or report task).
- Queue: `TIGER_2018_graphtri_rq`, `TIGER_2018_graphcore_rq` and
  `TIGER_2018_graphasym_rq` have no Stage2; this candidate is not trained and
  must not run concurrently with them.
- Baseline: `stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq` at
  `eb618fcc0a3bb615437b0b4804f6022cab953b5f`, copied file-by-file to
  `stage2_RQ-VAE/TIGER_2018_graphdisp_rq`.
- Hashes and actual diff: `BASELINE.json`, `CANDIDATE_DIFF.patch`.

## Implemented

- `graphdisp.py`: hash-bound undirected loader, `dispersion`, `disp_stats`,
  local/global neighbour-degree permutation controls, largest-remainder quotas,
  four-layer `stratified_centers`, degree-replacement control.
- `model/layers.py`: only `init_codebook_from_centers` and an optional
  `first_centers` parameter on `RQLayer.init_codebook`; no loss or forward
  changes.
- `model/model.py`: optional `first_centers` pass-through to the codebook
  initialization.
- `train_rqvae.py`: loads the frozen graph, computes `disp`, records the
  initialization metadata, and calls the custom first-level path; L2/L3 remain
  baseline.
- `scripts/disp_stats.py`, `scripts/init_evidence.py`,
  `scripts/loss_invariance.py`, `scripts/ddp_smoke.py`,
  `tests/test_graphdisp.py`.

## Evidence

- Full graph: `disp_stats.json`: 9,922 nodes, 9,882 valid, 40 masked,
  9 isolated; `disp` vs `deg` Spearman `0.46699579788221274`; every populated
  degree bucket has non-zero standard deviation.
- Local neighbour-degree multiset permutation: 0/9,882 changed rows, max
  absolute delta `8.88e-16`; global degree-label permutation: 9,882/9,882
  changed, mean absolute delta `0.468611`, p95 `1.164159`.
- Degree replacement: 6,326/9,882 layer assignments differ; quotas
  `[59,65,65,67]` vs dispersion `[64,64,64,64]`.
- Real initialization (no optimizer step): `init_evidence.json`: 9,892 train
  rows, 9,871 valid; four layers `[2468,2467,2468,2468]`; quotas/actual centers
  `[64,64,64,64]`; zero fallbacks; centers SHA
  `219fa203dc67d0ade395dda53f1713a5d77d8071dcc170311a9102c8554771be`.
- Loss/gradient receipt: `loss_invariance.json`; loss
  `0.060221944004297256` for both paths; quantization and coordinate losses
  equal; gradient norms equal; gradient norm sum `0.3151230323148251`.
- Tests: `pytest.txt`, `37 passed`.
- Four-rank gloo smoke: `ddp_smoke.txt`, `DDP_OK world=4
  loss=0.03865421 mode=four_layer`.

## Not run

No Stage2/Stage3 training, no replay, no SID export, no Stage3 score read and
no baseline retraining. The Issue explicitly assigns no training or analysis
task.

Commit: `667ca631696b22cbf71ddeb89404e3708f96c3f2`.
