# Issue #1126 whitebox review

## Verdict: PASS (first stage) with a recorded specification note

| requirement | result | evidence |
|---|---|---|
| 235 components; Z1/Z2/Z3 shape/valid | PASS | identity + target test |
| Z1=G(GZ), Z2=GZ, Z3=Z | PASS | `test_nested_targets_components_p0_and_composition` |
| P0 error Z1/Z2 `<1e-10` | PASS | `2.42e-14` / `2.44e-14` |
| beta=0 all three = Z bitwise | PASS | `test_beta_zero_is_phase1_bitwise` |
| kappa=0 gate Phase1 all three | PASS | `test_zero_gate_is_phase1_for_all_three_targets` |
| `G²` exp equivalence | **SPEC NOTE** | actual beta diff `3.058`; beta=1 diff `1.49e-13` |
| target rank/valid/masks | PASS | rank 32, valid 2,052, beta rows 1,563 |
| Z1 smoother than Z2 | PASS | Dirichlet `1591.08 < 1722.35` |
| prefix Q1+Q2+Q3 == quantized | PASS | `test_prefix_quantized_sums_to_model_quantized` |
| L1/L2 beta>0 mask; L3 valid; equal 1/3 | PASS | `test_nested_loss_masks_equal_weights_and_shared_head` |
| shared head/no new params | PASS | `head` unchanged; test |
| old single-target path not used | PASS | no `graph_coordinate_loss` call |
| model 4/4; codebook 256 | PASS | hashes and `CODEBOOK_SIZE` |
| A/L hashes unchanged | PASS | graph/target identity |
| target SHA/digest | PASS | `04fb320f...` / `0b1c9092...` |
| full tree tests | PASS | **71 passed** |
| no training | PASS | no Stage2/SID/Stage3/Stage4/R2 |

The exp-equivalence sentence is mathematically incompatible with the stated
`G` for `beta<1`; implementation follows the frozen gate and records both
measurements. No other defect found.
