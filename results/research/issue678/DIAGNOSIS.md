# Issue #678 diagnosis — SphericalCurvQuantRQ v2 on m3

## Activation

The v2 calibration is live, not a fallback:

- `kappa_pos = 0.4290848290232162`, `c = 0.4290848290232162`, `R = 1.5267258740644345`.
- All three RQ levels are `SphericalVQLayer`; startup raises if any level falls back to Euclidean.
- `geodesic_assignment_share = 1.0`; `z_over_R_max = 1.6235`; code radius 1.52661.
- SID admission passes: collision `0.27706107639588795` (< 0.40), occupancy `256/256/253`.

## Result

Stage3 generation `Dec-06-2026_01-21-59`, 4 ranks, 150 epochs, seed 42, beam 20:

- `1,883 / 24,772` hits, `R@10 = 0.0760132408`.
- `baseline_ref = 2,367` -> **-484 hits (-1.9538 pp)**.
- `S(m3) = 2,397` -> **-514 hits (-2.0749 pp)**.
- `#488 = 2,468` -> -585 hits; `base_rq = 2,093` -> -210; R2 163 = 2,550 -> -667; R2 123 = 2,566 -> -683.
- Row-level against the 2,367 baseline: 240 gained, 724 lost, net -484; 964/24,772 rows disagree.

## Interpretation

The spherical path is genuinely active and the SID is admissible, so this is a
mechanism result, not an activation bug.  The all-level Sinkhorn balancing plus
the code-separation penalty prevented the L1 collapse that invalidated the
unregularized runs, but the resulting L1 code is weak: `l1_hard_er = 8.1324`
and L1 entropy 7.992 bits.  The m3 expert loses recall at every comparison,
including the frozen Euclidean baseline, so the positive-curvature closedness
calibration is not a useful m3 quantization geometry in this form.

The earlier c=0.05 attempt (R=4.472) is not an official generation: it violated
`c=clamp(kappa_pos, c_min, c_max)` by setting c_max below kappa_pos and drove
L1 to one code.  It is retained only as a rejected diagnostic.

## Verdict

H1 (activation) **SUPPORTED**; H3 (c=0 fallback) **SUPPORTED**; H4 (admission)
**SUPPORTED**; H2 (m3 >= 2,397) **REFUTED**.  Per the issue rule this is an
active-mechanism failure, so m3 is **not** passed and ffl must not start.
