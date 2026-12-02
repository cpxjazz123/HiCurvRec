# Issue #458 contract

- Mode: `FROZEN` — mechanism-level export/statistics consistency fix; the issue
  explicitly forbids training, Stage2/Stage3, replay, and baseline retraining.
- Scope: `TIGER_2018_graphtri_rq/train_rqvae.py` and its dedicated tests.
- Required: export-time collision/unique/occupancy must describe the unbiased
  SID; biased epoch-end values get `biased_*` fields; fail closed before
  checkpoint/SID/train_end on inconsistency.
- Forbidden: changes to baseline, `assets/`, hyperparameters, seeds, or ablations.
