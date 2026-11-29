## #295 — acceptance frozen; INFRA_MODE=FROZEN; no training (checkpoint-bound L2 re-export)

Acceptance N1–N6 in `results/research/issue295/RUN_LOG.md`; body sha
`64dae6bd988bde9c…`.

Design: the frozen `beh_rq` checkpoint; the native L1 locked; only items whose L2 residual's two
nearest codes differ by ≤ the training-frozen threshold are resolved by the curvature score — the
mean within-group conditional BFS percentile over the item's same-L1 native training neighbours
grouped by their native L2 codes (direction HIGHER, #291 study). Missing group/tie → native. L3
recomputed from the chosen L2 residual. Controls: the co-occurrence percentiles and the within-cell
shuffled curvature percentiles under the same eligibility/threshold/fallback rules.
