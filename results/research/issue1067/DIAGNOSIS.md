# Issue #1067 diagnosis - post-hoc L3 calibration

## Root cause carried from #1065/#1066

v27 added a gated L3 cost bias inside the joint training objective. It improved
neither L3|L2 (0.6501 vs v26 0.6444) nor full hits (1,904 vs v26 2,072); instead
L1/L2 both regressed (11,717/3,904 vs 12,290/4,235). The L3 bias changed the
shared encoder/L2 residual trajectory before L3 could benefit.

## Fix

Keep the v26 L1/L2 path and objective frozen. Calibrate **only L3** after the
L2 prefix is fixed: inside each `(L1,L2)` bucket, replace an item's L3 code with
the code whose Phase-1 target centroid is closest to the item's graph context,
but only when the improvement exceeds a fixed margin. No training signal reads
this transform; export applies the same deterministic transform.

## Falsifiable prediction

If the v27 harm came from disturbing L1/L2, v28 must keep L1/L2 bitwise v26 and
can only change L3. If v28 still lands below v26, the post-hoc L3 signal itself
is uninformative (or target centroids are too coarse), and the line stops.
