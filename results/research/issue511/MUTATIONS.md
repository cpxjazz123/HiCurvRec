# Issue #511 mutation log

Each mutation is applied to the candidate source, one dedicated test is run
(must FAIL), then the original file is restored and the suite rerun.

| id | mutation | expected catcher | result |
|---|---|---|---|
| A | use `u_cat` instead of `u_noc` for the VQ call (removes the quant-loss curvature isolation) | `test_quant_loss_never_drives_the_curvature` | FAIL 1/1 (`mutation_a.log`) |
| B | make `tangent_compress` the identity (removes the bounded compression) | `test_bound_and_heavy_tail_stability` | FAIL 1/1 (`mutation_b.log`) |
| C | make `CurvBank.curvatures()` return zeros (freezes the geometry) | `test_all_four_curvatures_receive_nonzero_gradients_at_zero` | FAIL 1/1 (`mutation_c.log`) |
| D | drop the previous composite in `_assemble` (`return step` always; breaks the Moebius recurrence) | `test_zero_curvature_forward_and_gradients_equal_graphm3` (token mismatch; the hand-built cancellation test bypasses `_assemble`) | FAIL 1/2 (`mutation_d.log`) |
