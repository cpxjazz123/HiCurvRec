# Issue #593 diagnosis

## Observed
`#591` A 2,504, B 2,357. `kernel_sph_max` was exactly half of the `#579` value on both branches
(1.1335 vs 1.2671; 1.0470 vs 1.0941); `kernel_weight_min` on m3 was reported as 1.00003 instead
of the true product ~0.458; `num_components_valid` counted 2,074 instead of 4.

## Candidate causes
- H1: the duplicate `0.5` in `sph` is the only material defect; restoring it recovers the score.
- H2: the target-spectrum component scaling itself is the cause; the coefficient bug is cosmetic.
- H3: the frozen assignment/decoder remains binding; neither target repair moves the score.

## Discriminating evidence
H1 is tested by the new v2 A run: if the score returns to the `#579` band, the coefficient was
material. H2 is tested by B: repaired m3 target still differs from `#488` by component scaling;
if B remains below 2,468 while A passes, the scaling/assignment is not sufficient. H3 is the
null that both repaired branches fail.

## Six admission answers
1. Fix the four audited implementation defects before drawing any scientific conclusion.
2. The half-coefficient and misreported diagnostics are measured in `#591` identity/code.
3. Restoring `sph` changes the actual target weights, not just metadata.
4. New independent v2 trees and a corrected analysis binding; no parameter tuning.
5. Gate hits and calibrated kernel diagnostics.
6. Either the repaired coefficient recovers the score or the negative result rules out the target
   repair as the cause.
