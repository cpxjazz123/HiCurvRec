# Issue #983 DIVERGENCE

Phase A used `run_det.py` in two independent processes per ARM, seed 42, 10
epochs. No divergence was observed after the shared launcher was installed.

| ARM | first_batch | init | epoch-loss | SID | verdict |
|---|---|---|---|---|---|
| base_rq deterministic calibration | equal | equal | equal | equal | PASS |
| SimCIT (Gumbel + KMeans init) | equal | equal | equal | equal | PASS |

Residual operations: none observed within these two ARMs for the 10-epoch span.
KMeans is forced to `random_state=seed, n_init=1, lloyd` under a single-thread
threadpool; DataLoader workers are 0 in both trees. If a later ARM introduces a
new op (e.g. non-deterministic scatter/index_add), record it here with the first
diverging epoch and the minimal op span before requesting a formal run.
