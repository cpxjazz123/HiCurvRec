# VERDICT — Issue #685 (BiSpectralProductCurvRQ, ffl)

**ACTIVE MECHANISM, NEGATIVE RESULT. FFL EXPERT NOT PASSED.**

- VQ and graphffl frozen; bidirectional top-16 right/left singular embedding.
- Stage2 `stage2_2e72be5bf45249cc8195e48c1fb1cdd7`: alpha `0.5907536546`,
  c_out `0.0245931782`, c_in `-0.0013964197`; alpha/c_out/c_in gradients
  nonzero; alpha0 target equals T0.
- SID: collision `0.0862729288`, occupancy `227/255/256`, quant error
  `0.0526`, effective rank `6.223`.
- Stage3 `Dec-06-2026_03-44-53`: **2,264 / 24,772**, `R@10=0.0913935088`.
- Deltas: baseline 2,304 -> -40 (-0.1615 pp); S(ffl) 2,334 -> -70; #683
  2,321 -> -57; base_rq 2,093 -> +171; R2 163 2,550 -> -286; R2 123 2,566 -> -302.
  Row swaps: 432 gained, 472 lost, 904 disagree.
- Stage4 `audit_20261205T165414Z`: PASS, archive_ready=true, issues=[].
- R2: `r2:genrec/367/`. Tests: 43 passed; 5/5 mutations.

H2/H4 supported; H1/H3 refuted.  The bidirectional product geometry is active
but worse than #683 and below the frozen baseline; ffl is not passed.
