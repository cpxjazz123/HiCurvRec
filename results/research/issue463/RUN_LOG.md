# Issue #463 run log

- 2026-12-02: read the issue; mode `FROZEN` (the Issue explicitly says code
  acceptance only: no analysis, training, or report task).
- Baseline tree: `stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq` at
  `4011972abcdf367763afd372256de036cbe030a1`; copied file-by-file to
  `stage2_RQ-VAE/TIGER_2018_graphasym_rq`.
- Candidate source hashes and baseline hashes: `BASELINE.json`.
- Actual candidate diff: `CANDIDATE_DIFF.patch`.

## Implemented

- `graphasym.py`: hash-bound forward/reverse CSR loader, `asymmetry`,
  `asym_stats`, direction-permutation control, `rolebar`,
  `degree_replacement_control`, and detached item×code `asym_bias`.
- `model/layers.py`: L1-only public-Sinkhorn statistics and assignment bias;
  `_indices` hard rule unchanged; L2/L3 receive no bias.
- `model/model.py`: `item_ids` plumbing and `set_asym_prior`/`clear_asym_prior`.
- `train_rqvae.py`: graph identity checks, `ASYMM_ETA=0.01`, item ids in
  training/eval, unbiased export after `clear_asym_prior()`, export consistency
  assertion before writes, separate `biased_*` diagnostics.
- `scripts/asym_stats.py`, `scripts/asymbar_control.py`,
  `scripts/ddp_smoke.py`, `tests/test_graphasym.py`.

## Evidence

- Trace recomputation: `trace_evidence.json`; rows 24,772, hits 1,939,
  R@10 0.07827385758114; L1 first-drop rank<20 47/14,253, median 72.
- Graph stats: `asym_stats.json`: 9,922 nodes, 9,882 valid, 40 masked,
  9 isolated; actual unique directed pairs 118,942; metadata field 858,996
  (difference 740,054); README 118,942 (difference 0); asym vs out+in
  Spearman -0.002026089362484588.
- Degree-replacement control: `asymbar_control.json`: 9,892 training rows,
  max abs difference 58.2109, mean abs difference 24.0582, Pearson -0.2110.
- Direction-permutation control: 29,990/60,299 upper edges reversed;
  changed rows 8,436/9,882; mean abs asym delta 0.31136; max 2.0.
- Full candidate tests: `pytest.txt`, 40 passed.
- Four-rank gloo smoke: `ddp_smoke.txt`, `DDP_OK world=4`.

## Not run (authorized boundary)

No Stage2 training, no Stage3 training, no replay, no Stage3 score read, and no
baseline retraining. The Issue explicitly does not assign a training or
analysis task.

Commit: `9a5948276` (candidate, mechanism, tests, docs) + `0ac87adb3` (copied baseline files and evidence).
