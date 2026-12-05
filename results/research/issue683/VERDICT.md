# VERDICT — Issue #683 (DirectedCurvCorrectionRQ, ffl)

**ACTIVE MECHANISM, NEGATIVE RESULT. FFL EXPERT NOT PASSED.**

- VQ and graphffl logic frozen; `model/layers.py` and `graphffl.py` copied unchanged.
- Stage2 `stage2_8f3c04fb093b4a44b32d3067f80695d3`: alpha_final `0.5908373992`,
  c_final `0.0946860040`, alpha_grad `0.0019311`, c_grad `7.97e-08`;
  alpha0 target equal T0.
- Stage2 SID: collision `0.0889941544`, occupancy `237/256/256`, quant error
  `0.0529`, effective rank `6.610`.
- Stage3 `Dec-06-2026_03-18-51`: **2,321 / 24,772**, `R@10=0.0936944938`.
- Deltas: baseline_ref 2,304 -> +17 (+0.0686 pp); S(ffl) 2,334 -> -13
  (-0.0525 pp); base_rq 2,093 -> +228; R2 163 2,550 -> -229; R2 123 2,566 -> -245.
  Row swaps: 446 gained, 429 lost, 875 disagree.
- Stage4 `audit_20261205T162817Z`: PASS, archive_ready=true, issues=[].
- R2: `r2:genrec/366/`. Tests: 43 passed (including 7 directed tests); 5/5 mutations.

H2/H4 supported; H1/H3 refuted at the S(ffl) threshold.  Directional geometry
helps over the symmetric baseline but is not enough for ffl; ffl is not passed.
