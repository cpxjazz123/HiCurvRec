# Issue #681 diagnosis — GeodesicLossCurvRQ on m3

## Root cause addressed

`#678` showed that bending the **quantizer/codebook** geometry hurts m3.  This
round keeps the frozen Euclidean VQ (its `model/layers.py` is byte-identical to
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`) and moves curvature into the
**supervision geometry**: the readout prediction and target are compared by a
constant-curvature geodesic distance with a learned signed `c`.

## Stage2 activation

- Run `stage2_e7af85ccc15b4029a08baa0bcb3a820d`.
- `c = 0.5·tanh(theta)`, `theta_0=0`, `c_init=0`; final `c=0.0712234303`,
  `R=3.7470420`, `theta_final=0.1434222`, `c_grad_last=0.0077444`.
- `c` moved away from zero; the positive-curvature branch was called.  It did
  not self-degenerate to zero.
- SID admission: collision `0.0447490425`, occupancy `247/255/256`,
  quant error `0.0799`, effective rank `4.665`.
- `l1_hard_er=16.4665`; entropy `7.4991/12.2482/13.1717` bits.
- VQ `model/layers.py` sha256 equals the frozen baseline
  `54b474eed8f2898fed82683b64012298746a7863cb5620642002849cd2564b4c`.

## Result

Stage3 pending.

## Final result

Stage3 `Dec-06-2026_02-29-33`: **2,178 / 24,772**, `R@10=0.0879218472`.
vs baseline_ref 2,367: **-189 (-0.7630 pp)**; vs S(m3) 2,397: **-219**.
`base_rq=2,093` is +85, so supervision-only curvature helps over the plain base
but is still below the Euclidean m3 baseline.  `c` stayed nonzero (0.0712) and
its gradient was nonzero, so this is an active-mechanism negative, not a
fallback/self-degeneration.  Stage4 PASS and R2 `r2:genrec/365/`.
