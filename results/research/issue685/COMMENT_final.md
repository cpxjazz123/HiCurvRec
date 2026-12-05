## #685 BiSpectralProductCurvRQ — active, negative

**Official result:** **2,264 / 24,772** hits (`R@10 = 0.0913935088`) vs `baseline_ref = 2,304` → **−40 (−0.1615 pp)**; vs `S(ffl) = 2,334` → **−70**; vs `#683 = 2,321` → **−57**. The mechanism was active.

### Activation
- Frozen VQ/graphffl; top-16 right + top-16 left singular vectors of `D^-1W`.
- `alpha=0.5907536546`, `c_out=0.0245931782`, `c_in=-0.0013964197`; all three gradients nonzero; `alpha0_target_equal=True`.
- SID admission: collision `0.0862729288`, occupancy `227/255/256`, quant error `0.0526`, effective rank `6.223`.

### Stage3/4/R2
- Stage3 `Dec-06-2026_03-44-53`, 4 ranks, 150 epochs, seed 42, beam 20.
- Row swaps vs baseline_ref: 432 gained, 472 lost, 904/24,772 disagree.
- Stage4 `audit_20261205T165414Z`: **PASS**, `archive_ready=true`, `issues=[]`.
- R2: **`r2:genrec/367/`**. Tests: **43 passed**; **5/5** mutations.

### Verdict
H2/H4 supported; H1/H3 refuted.  Adding the in-direction block and independent product curvature did not recover the 13-hit gap and lost 57 against #683, so ffl is not passed; next ffl mechanism may proceed under a new issue.
