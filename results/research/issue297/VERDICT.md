# Issue #297 — VERDICT (offline falsification; the downstream is not tested)

## What was tested and why offline

The issue allows the offline falsification path explicitly (§②: "若充分支持的隔离数据排除预注册的
最小有意义增量,记录离线证伪并停止训练准入"; §⑥: "离线充分证伪则报告离线负结果,保持下游未检验").
The mechanism's premise: the conditional sectional curvature identifies, among the native contrastive
negatives, more reliable separators — items unlikely to be true later associates — so a logit bias
`log(1 + lambda * s)` on them can protect P while controlling N/C. The premise is testable entirely
offline: do high (or low) curvature percentiles rank the **true separators** above the **suspected
false negatives**?

## Design (frozen before running)

* per user the training rows split 50/50 (early graph / late labels); the early half splits again
  into window A (direction) and window B (validation);
* candidate negatives: legal uniform items (excluding the anchor's history, seen items, observed
  target), 5 per early row, seed 42;
* a negative is a suspected **false negative** iff the pair appears among the anchor's later
  transitions; otherwise a **true separator**;
* signal: the conditional percentile of the pair's mean BFS sectional curvature
  (`weights_2018.npz`, the #291 table); matched by the pre-registered cells (degree quartile,
  min(CN,3), directed pattern);
* gate: the directional AUC on window B >= 0.55 with the bootstrap 95 % CI lower bound > 0.50.

## Results (`STUDY_297.json`)

| quantity | value |
|---|---|
| window rows | A 34,555 / B 26,414 / late 70,868 |
| negatives measured (coverage) | A 2,021 / B 1,705 |
| suspected false-negative share | 30.33 % (A) / 30.32 % (B) |
| direction window (A) AUC_high | 0.4773 → direction **LOW** |
| validation (B) directional AUC | **0.5092** |
| 95 % bootstrap CI | **[0.4793, 0.5405]** |
| gate | AUC >= 0.55 and CI lower > 0.50 |

**The validation AUC is 0.509 with the CI entirely below the 0.55 threshold and its lower bound
below 0.50**: the curvature percentile does not separate true negatives from suspected false
negatives beyond chance in the independent training window. The premise of the negative-bias
mechanism is falsified offline.

## Consequences

* **Specification report**: the mechanism (bias `log(1 + lambda s)` on eligible negatives) is
  implementable, but its signal fails the pre-registered separation test; the implementation report
  is therefore not required (no training admission, per §②).
* **Activation report**: not run — the training admission is stopped by design; the downstream
  (training/SID/P-N-C) is **not tested** per §⑥.
* **Uncertainty**: the test uses the same conditional percentile table as the seven previous
  placements; the conclusion is about *that* signal definition. Alternative curvature estimators
  (e.g. the per-item κ-table) were already shown weaker (#291: AUC 0.496 on persistence), and the
  BFS estimator is the strongest available. The negative result is therefore about the strongest
  available curvature signal.
* **Provenance note** (from the issue's §① critique of #296): the SID hash scope in this series is
  the full-file sha256 of each run-dir `item_sids.json`; the evaluation files record the same
  strings, and the #296 verdict/comments are aligned on that scope.

## Status

Offline gate FAIL → **offline negative result recorded; training admission stopped; the downstream
is not tested** (issue §②/§⑥). Closed accordingly.
