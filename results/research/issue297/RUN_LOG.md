# Issue #297 — RUN_LOG

## Freeze (2026-11-29)

* issue: #297 `Stage2: conditional sectional curvature bias for native contrastive negatives`
* body: `results/research/issue297/ISSUE_BODY.md`, sha `09e4aa6d195a1633…` (4,491 chars)
* INFRA_MODE = `FROZEN`.

## The declared gate (issue §② and §⑥)

The issue explicitly allows an offline falsification path: if the sufficiently supported isolation
data exclude the pre-registered minimal meaningful increment, the offline negative result is
recorded and the training admission stops ("保持下游未检验"). The offline test here:

* per user, the training rows split 50/50; the early half builds the graph and the signal; the late
  half supplies the label;
* candidate negatives: for each early anchor, legal uniform negative items (not in the history, not
  the observed target), 5 per row, seed 42;
* a negative is a **suspected false negative** iff the pair (anchor, item) appears in the anchor's
  late transitions; otherwise it is a **true separator**;
* signal: the conditional percentile of the pair's mean BFS sectional curvature
  (`weights_2018.npz`, the #291 table);
* matched cells: (undirected-degree quartile, min(common neighbours, 3), directed pattern) — the
  same pre-registered cells;
* **pre-registered minimal meaningful increment**: AUC (curvature ranks true separators above false
  negatives) >= 0.55 with the bootstrap 95 % CI lower bound > 0.50.

If the interval excludes this threshold, the offline falsification is recorded and no training runs.

## Frozen downstream protocol (only if the offline gate passes)

The bias `log(1 + lambda * s)` on the eligible native negatives' logits (s the non-negative clipped
score; lambda, the support rate and the bias cap frozen before the runs), the three arms (native,
candidate, co-occurrence and shuffled controls), and the joint acceptance inherited from #296
(P vs native and both controls, CI lower bounds > 0; N/C not risen; the #277 evaluator, the 2018
population, 24,772 rows; the SID hash scope = the full-file sha256 of the run-dir `item_sids.json`).

## Result: offline falsification

* Windows: A 34,555 / B 26,414 rows; negatives measured 2,021 / 1,705; suspected false-negative
  share 30.33 % / 30.32 %.
* Direction window A: AUC_high 0.4773 → direction LOW.
* Validation window B: directional AUC **0.5092**, 95 % CI [0.4793, 0.5405] — below the frozen gate
  (AUC >= 0.55, CI lower > 0.50).
* The curvature percentile does not separate true negatives from suspected false negatives beyond
  chance. **Offline falsified**: the training admission is stopped and the downstream stays untested
  (issue §②/§⑥).
