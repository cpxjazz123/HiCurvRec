# Issue #320 — RUN_LOG

## Freeze (2026-11-30)

* issue: #320; body sha `1bf1f4fb64f6c803`; read-only; the seven protocol-comparable 2018 Stage3
  models; a replay recording the step-2 (L2) top-20 candidates given the true L1 beam; the true L2's
  step-2 rank (reproduced), then the ranking of the true L2 among those candidates by two training-
  only signals: the matched co-occurrence weight and the matched curvature weight (#312's pair
  table: within-stratum distribution-matched w_curv / w_cooc, mean per L2 prefix; missing prefix ->
  the anchor's mean). Pre-registered: the paired difference of the true-L2 rank (curv − cooc) with
  user CIs; the per-model replication.
* No training; beam/SID/Sinkhorn unchanged; the diagnostic does not enter R@10.

## Results

* L2-in-top-20 (the model's own decode): 36.7–48.8 % (median rank 21–49). The true L2 is pruned at
  step 2 for the majority — consistent with #311.
* Signal comparison (rank curv − cooc; negative = curvature better): base +0.020 [−0.038, +0.079];
  rq +0.054 [−0.005, +0.111]; beh2ad +0.275 [+0.212, +0.337]; dcb +0.548 [+0.477, +0.623];
  rgeo +0.014 [−0.044, +0.074]; brM2 −0.134 [−0.189, −0.077]; brLH −0.112 [−0.169, −0.053].
  Coverage 15–29 %; pairs with curvature better 47–51 %, cooc better 9–18 %.
* The direction is **inconsistent** across models (2 clearly favor curvature, 2 clearly favor
  cooc, 3 neutral) → no reliable incremental curvature signal; negative result.
