# Issue #683 diagnosis — DirectedCurvCorrectionRQ on ffl

## Root cause addressed

The frozen FFL target `T0` symmetrises the directed forward graph, losing
direction.  This round keeps the Euclidean target and VQ, but mixes a
deterministic directed singular-vector embedding through a learned gate:

`T = T0 + alpha·(exp_0^c(R) - T0)`, `alpha = clamp(theta_alpha,0,1)`,
`c = 0.5·tanh(theta_c)`.  No graph curvature enters `c`.

## Stage2 activation

- Run `stage2_8f3c04fb093b4a44b32d3067f80695d3`.
- `alpha_final=0.5908373992`, `c_final=0.0946860040`, `R=3.249...`;
  `alpha_grad=0.0019311`, `c_grad=7.97e-08` (nonzero).
- `alpha0_target_equal=True`; target delta norm is nonzero at the final gate.
- SID admission: collision `0.0889941544`, occupancy `237/256/256`,
  quant error `0.0529`, effective rank `6.610`.
- `l1_hard_er=11.0393`; entropy `7.4152/12.0009/13.0526` bits.

## Result

Stage3 pending.

## Final result

Stage3 `Dec-06-2026_03-18-51`: **2,321 / 24,772**, `R@10=0.0936944938`.
vs baseline_ref 2,304: **+17 (+0.0686 pp)**; vs S(ffl) 2,334: **-13 (-0.0525 pp)**.
`base_rq=2,093` is +228.  Alpha=0.5908 and c=0.0947, both gradients nonzero,
so the mechanism was active.  It recovers direction and beats the frozen
baseline, but misses the S(ffl) bar by 13 hits; this is an active negative.
Stage4 PASS and R2 `r2:genrec/366/`.
