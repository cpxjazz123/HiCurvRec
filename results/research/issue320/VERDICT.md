# Issue #320 — VERDICT

## Method

Seven protocol-comparable 2018 models; the replayed step-2 (L2) candidates given the true L1 beam
(the true L2's rank reproduced); the true L2's ranking among the ≤20 competing L2 prefixes by two
training-only signals from #312's pair table: the within-stratum distribution-matched co-occurrence
weight and curvature weight, averaged per L2 prefix (missing prefix → the anchor's mean). Paired
rank difference (curv − cooc), user-level bootstrap; a separate row set for the pruned-true-L2
cases; no training, the official beam untouched; the diagnostic is not R@10.

## Results

| model | coverage | L2 rank by cooc | by curvature | Δ (curv−cooc) | 95 % CI |
|---|---|---|---|---|---|
| base | 15.4 % | 2.538 | 2.558 | +0.020 | [−0.038, +0.079] |
| rq | 18.4 % | 2.664 | 2.717 | +0.054 | [−0.005, +0.111] |
| beh/2ad | 20.2 % | 2.760 | 3.035 | **+0.275** | [+0.212, +0.337] |
| beh/dcb | 28.9 % | 3.365 | 3.913 | **+0.548** | [+0.477, +0.623] |
| rgeo | 16.3 % | 2.851 | 2.864 | +0.014 | [−0.044, +0.074] |
| brM2 | 15.5 % | 2.797 | 2.663 | **−0.134** | [−0.189, −0.077] |
| brLH | 17.3 % | 2.626 | 2.514 | **−0.112** | [−0.169, −0.053] |

* The signal direction flips across models: curvature ranks the true L2 better only in brM2/brLH
  (−0.13/−0.11), cooc clearly better in beh/2ad/dcb (+0.28/+0.55), and three models are neutral.
  **No reliable incremental curvature signal** — the negative result the acceptance names.
* The pruned-true-L2 rows: the true L2 sits ~2.4–3.4 among the 20 competitors under both signals
  (near-identical), so neither training-graph signal would rescue the pruned samples.
* Coverage is low (15–29 % of rows have the anchor in the training pair table), a boundary on how
  far any conclusion can generalize.

## Conclusion

Curvature does **not** provide a stable incremental ranking signal over co-occurrence at the L2
pruning point; per the acceptance rule this is a negative result and the aux-head line is not to be
continued on its basis. The model-consistent finding remains: the true L2 is pruned at step 2 for
the majority of samples, and the training-graph signals do not separate it from the hard
competitors.

Artifacts: `REPLAY_320.json`, `CANDS_320_<model>.npz`, `analysis_320.py`, `ANALYSIS_320.json`.
