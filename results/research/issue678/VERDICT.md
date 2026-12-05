# VERDICT — Issue #678 (learnable manifold curvature)

**ACTIVE MECHANISM, NEGATIVE RESULT. M3 EXPERT NOT PASSED.**

- `c = 0.3756237030`, `R = 1.6316368498`; `c` initialized at 0.25, learned
  upward; final `c_grad=0.0172169` (nonzero). All 3 layers spherical,
  `geodesic_assignment_share=1.0`.
- Stage2 SID: collision `0.2556944164`, occupancy `256/255/250`.
- Stage3 official `Dec-06-2026_01-55-34`: **1,887 / 24,772**, `R@10=0.0761747134`.
- Deltas: baseline_ref 2,367 -> -480 (-1.9377 pp); S(m3) 2,397 -> -510
  (-2.0588 pp); #488 2,468 -> -581; base_rq 2,093 -> -206; R2 163 2,550 ->
  -663; R2 123 2,566 -> -679. Row swaps: 275 gained, 755 lost, 1,030 disagree.
- Stage4 `audit_20261205T150432Z`: **PASS**, `archive_ready=true`, `issues=[]`.
- R2: **`r2:genrec/363/`**. Tests: 58 passed.
- `c=0` fallback is the frozen Euclidean layer (tested); no graph curvature is
  used to compute `c`.

H2 (activation) and H4 (fallback) supported; **H3 refuted**. This is a
scientific negative: the issue's `>= 2,397` condition is not met, so m3 is not
passed and ffl must not start. The result is complete and archived.
