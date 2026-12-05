# Issue #685 diagnosis — BiSpectralProductCurvRQ

## Root cause addressed

`#683` used only right singular vectors (out-direction) and reached 2,321, 13
short of S(ffl). FFL direction is bidirectional: this round uses top-16 right
and top-16 left singular vectors of `D^-1W`, each with its own learnable
curvature, mixed through a zero-initialized gate.

## Stage2 activation

- Run `stage2_2e72be5bf45249cc8195e48c1fb1cdd7`.
- `alpha=0.5907536546`, `c_out=0.0245931782`, `c_in=-0.0013964197`;
  `alpha_grad=0.0019007`, `c_out_grad=3.71e-08`, `c_in_grad=5.48e-10`.
- `alpha0_target_equal=True`; target delta nonzero at final gate.
- SID admission: collision `0.0862729288`, occupancy `227/255/256`,
  quant error `0.0526`, effective rank `6.223`.
- `l1_hard_er=11.3157`; entropy `7.4266/11.9670/13.0599` bits.

## Result

Stage3 pending.

## Final result

Stage3 `Dec-06-2026_03-44-53`: **2,264 / 24,772**, `R@10=0.0913935088`.
vs baseline_ref 2,304: **-40 (-0.1615 pp)**; vs S(ffl) 2,334: **-70**;
vs #683 2,321: **-57**.  `base_rq=2,093` is +171.
Alpha=0.5908, c_out=+0.02459, c_in=-0.001396; all gradients nonzero.  The
mechanism was active but adding the left singular block and a second curvature
did not improve over #683; it lost 57 hits.  Stage4 PASS and R2 `r2:genrec/367/`.
