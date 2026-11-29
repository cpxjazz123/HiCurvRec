## #320 — result: curvature has no reliable incremental signal at the L2 prune point

Read-only: the seven models' step-2 (L2) candidates replayed given the true L1 beam (the true L2
rank reproduced); the true L2's rank among the ≤20 competitors by #312's matched co-occurrence and
matched curvature weights (mean per prefix; anchor-mean fallback), paired user CIs.

| model | coverage | rank cooc | rank curv | Δ (curv−cooc) [95 % CI] |
|---|---|---|---|---|
| base | 15.4 % | 2.538 | 2.558 | +0.020 [−0.038, +0.079] |
| rq | 18.4 % | 2.664 | 2.717 | +0.054 [−0.005, +0.111] |
| beh/2ad | 20.2 % | 2.760 | 3.035 | **+0.275** [+0.212, +0.337] |
| beh/dcb | 28.9 % | 3.365 | 3.913 | **+0.548** [+0.477, +0.623] |
| rgeo | 16.3 % | 2.851 | 2.864 | +0.014 [−0.044, +0.074] |
| brM2 | 15.5 % | 2.797 | 2.663 | **−0.134** [−0.189, −0.077] |
| brLH | 17.3 % | 2.626 | 2.514 | **−0.112** [−0.169, −0.053] |

The direction flips across models (2 favor curvature, 2 cooc, 3 neutral) → **no reliable
incremental curvature signal**; negative result per the acceptance rule. The pruned-true-L2 rows
rank ~2.4–3.4 for both signals (near-identical) — neither training-graph signal would rescue the
pruned samples. Coverage 15–29 % is a boundary. The official beam/SID/Sinkhorn untouched; the
diagnostic does not count as R@10. No further aux-head swap on this basis.
Evidence: `results/research/issue320/{ANALYSIS_320.json,REPLAY_320.json,VERDICT.md,analysis_320.py}`.
