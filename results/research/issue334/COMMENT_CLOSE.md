## Closing #334 without a downstream verdict (owner instruction 2026-11-30)

The soft-mix mechanism was implemented (925 divergent slots, 50/50 per-row blend of the unweighted
and weighted branch losses with the same negatives; endpoint trees MIX_WEIGHT 0/1), and the
owner-approved long-term branch fix landed: the legacy `[B,B,8]` cross-batch broadcast is replaced
by the per-row `[B,8]` formula with the positive slice on the candidate axis, covered by a
regression test (red on the legacy formula 4.5319 vs the per-row 2.7853; green within 1e-4 with the
cross-row isolation check). The fix also cut the Stage2 wall clock 70.1 s → 44.8 s / 1000 epochs.

Fixed-formula Stage2 results: brMIX (seed 42) collision 0.052610; brMIX43 (seed 43) 0.057448. The
endpoint controls (mixU/mixU43/mixWt/mixWt43) were stopped; no Stage3 runs were made for the fixed
arms. All prior branch arms were trained with the legacy formula and stand as measured. State:
`results/research/issue334/CLOSE.md`.
