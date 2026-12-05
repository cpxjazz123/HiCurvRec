# Issue #678 diagnosis — learnable manifold curvature (final)

## Owner correction

Positive-closure / clustering / ORC / Forman are graph curvatures and are **not**
valid sources for the manifold curvature.  The official round uses
`c = c_max * sigmoid(theta)` with Stage2 optimizing `theta`.

## Root cause addressed

`#675` fed a graph-curvature sign into a manifold parameter and hit `c=0`, so
the spherical branch was never called.  The learnable parameter removes that
failure mode; graph curvature is report-only.

## Activation evidence

- Stage2 run `stage2_4a927e198af44f859fa7ab1cdcca9efb`.
- `c_init=0.25` -> `c_final=0.3756237030`; `R_final=1.6316368498`;
  `theta_final=1.1052761078`; `c_grad_last=0.0172168873`.
- All 3 RQ levels spherical; `geodesic_assignment_share=1.0`;
  `z_over_R_max=1.6590`; code radius 1.631637.
- SID admission: collision `0.2556944164`, occupancy `256/255/250`, quant error
  `0.643` (warning only), effective rank `2.335`.
- `l1_hard_er=8.2757`; entropy 7.9922/12.6627/12.6663 bits.

## Result

Stage3 generation `Dec-06-2026_01-55-34`, 4 ranks, 150 epochs, seed 42, beam 20:

- `1,887 / 24,772` hits, `R@10 = 0.0761747134`.
- `baseline_ref=2,367` -> **-480 hits (-1.9377 pp)**.
- `S(m3)=2,397` -> **-510 hits (-2.0588 pp)**.
- `#488=2,468` -> -581; `base_rq=2,093` -> -206; R2 163=2,550 -> -663;
  R2 123=2,566 -> -679.
- Row-level vs baseline_ref: 275 gained, 755 lost, net -480; 1,030/24,772 rows
  disagree.

## Interpretation

`c` did not collapse: it moved from 0.25 to 0.3756 with a nonzero gradient, so
this is an active-mechanism result, not a fallback.  The learnable curvature is
stable and the SID is admissible, but the spherical quantizer still loses about
480 hits against the frozen Euclidean m3 baseline.  The prior c=0.429
graph-calibration run (1,883) and this learnable run (1,887) agree within the
same regime; changing the source of `c` does not rescue m3.

## Verdict

H2 (activation) **SUPPORTED**; H4 (c=0 fallback) **SUPPORTED**; H3 (active
mechanism >= 2,397) **REFUTED**.  This is an honest negative; m3 is not passed
and ffl must not start.  Stage4 PASS and R2 `r2:genrec/363/` archive the result.
