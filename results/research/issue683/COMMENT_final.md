## #683 DirectedCurvCorrectionRQ — active, negative

**Official result:** **2,321 / 24,772** hits (`R@10 = 0.0936944938`) vs `baseline_ref = 2,304` → **+17 (+0.0686 pp)**; vs `S(ffl) = 2,334` → **−13**. The mechanism was active, not a fallback.

### Activation
- Frozen VQ and `graphffl.py`; directed embedding from top-32 right singular vectors of `D^-1 W`.
- `alpha_final=0.5908373992`, `c_final=0.0946860040`; `alpha_grad=0.0019311`, `c_grad=7.97e-08`; `alpha0_target_equal=True`.
- SID admission: collision `0.0889941544`, occupancy `237/256/256`, quant error `0.0529`, effective rank `6.610`.

### Stage3/4/R2
- Stage3 `Dec-06-2026_03-18-51`, 4 ranks, 150 epochs, seed 42, beam 20.
- Row swaps vs baseline_ref: 446 gained, 429 lost, 875/24,772 disagree.
- Stage4 `audit_20261205T162817Z`: **PASS**, `archive_ready=true`, `issues=[]`.
- R2: **`r2:genrec/366/`**. Tests: 7 directed tests + baseline; **5/5** mutations.

### Verdict
H2/H4 supported; H1/H3 refuted at the S(ffl) threshold.  Directional geometry improves over the symmetric baseline (+17) but misses S(ffl) by 13, so ffl is not passed; next ffl mechanism may proceed under a new issue.
