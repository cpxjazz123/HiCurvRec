# VERDICT — Issue #681 (GeodesicLossCurvRQ)

**ACTIVE MECHANISM, NEGATIVE RESULT. M3 EXPERT NOT PASSED.**

- Frozen Euclidean VQ preserved; `model/layers.py` sha256 equals baseline
  `54b474eed8f2...`.
- Learned signed curvature: `c=0.0712234303`, `R=3.7470420`, `theta=0.1434222`,
  `c_grad_last=0.0077444`; c moved away from zero and the positive/sphere branch
  was used.
- Stage2 SID: collision `0.0447490425`, occupancy `247/255/256`, quant error
  `0.0799`, effective rank `4.665`.
- Stage3 `Dec-06-2026_02-29-33`: **2,178 / 24,772**, `R@10=0.0879218472`.
- Deltas: baseline_ref 2,367 -> -189 (-0.7630 pp); S(m3) 2,397 -> -219
  (-0.8841 pp); #488 2,468 -> -290; base_rq 2,093 -> +85; R2 163 2,550 -> -372;
  R2 123 2,566 -> -388. Row swaps: 327 gained, 516 lost, 843 disagree.
- Stage4 `audit_20261205T153836Z`: PASS, archive_ready=true, issues=[].
- R2: `r2:genrec/365/`. Tests: 50 passed; 5/5 mutations detected.

H2/H4 supported; H1/H3 refuted for the pass threshold. Supervision-only
curvature improves over `base_rq` but is still below the Euclidean m3 baseline;
m3 is not passed and ffl must not start.
