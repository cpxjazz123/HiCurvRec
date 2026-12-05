## #681 GeodesicLossCurvRQ — active mechanism, negative

**Official result:** **2,178 / 24,772** hits (`R@10 = 0.0879218472`) vs `baseline_ref = 2,367` → **−189 hits (−0.7630 pp)**; vs `S(m3) = 2,397` → **−219**. The learned curvature was active, not a fallback.

### Activation
- Frozen Euclidean VQ preserved; `model/layers.py` sha256 matches baseline `54b474eed8f2...`.
- `c = 0.5·tanh(theta)`, `theta_0=0`, final `c=0.0712234303`, `R=3.7470420`, `theta=0.1434222`, `c_grad_last=0.0077444`; `c` moved away from zero and called the positive-curvature branch.
- SID admission: collision `0.0447490425`, occupancy `247/255/256`, quant error `0.0799`, effective rank `4.665`.

### Stage3/4/R2
- Stage3 `Dec-06-2026_02-29-33`, 4 ranks, 150 epochs, seed 42, beam 20.
- Row swaps vs baseline_ref: 327 gained, 516 lost, 843/24,772 disagree.
- Stage4 `audit_20261205T153836Z`: **PASS**, `archive_ready=true`, `issues=[]`.
- R2: **`r2:genrec/365/`**.
- Tests: **50 passed**; **5/5** mechanism mutations detected.

### Verdict
H2/H4 supported; H1/H3 refuted. Supervision-only curvature improves over `base_rq` (+85) but remains below the Euclidean m3 baseline, so m3 is **not** passed and ffl must not start. Next m3 expert mechanism may proceed under a new issue.
