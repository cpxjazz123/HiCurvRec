# Issue #1128 whitebox review

## Verdict: PASS (first stage) with inherited spec note

| requirement | result | evidence |
|---|---|---|
| 235 components; targets shape/valid | PASS | identity + target test |
| `Z1=G(GZ)` | PASS | `test_coarse_l1_targets_p0_and_composition` |
| `Z2=Z3=Z` bitwise | PASS | same test |
| P0 error Z1 `<1e-10` | PASS | `4.8599e-14` |
| beta=0 three targets = Z | PASS | `test_beta_zero_is_phase1_bitwise` |
| kappa=0 gate all three Phase1 | PASS | zero gate test |
| target rank/valid/beta mask | PASS | rank 32, valid 2,052, beta rows 1,563 |
| Z1 smoother than Z2 | PASS | Dirichlet `1591.08 < 1896.17` |
| prefix Q1+Q2+Q3 == quantized | PASS | `test_prefix_quantized_sums_to_model_quantized` |
| L1/L2 masks; L3 valid; equal weights | PASS | `test_nested_loss_masks_equal_weights_and_shared_head` |
| shared head/no new params | PASS | trainer test |
| old L2=GZ path not used | PASS | v53 target has Z2=Z; source inspection |
| model 4/4; codebook 256 | PASS | hashes |
| A/L hash unchanged | PASS | graph/identity |
| target SHA/digest | PASS | `6d3f6ab2...` / `0b943123...` |
| full tree tests | PASS | **71 passed** |
| no training | PASS | no Stage2/SID/Stage3/Stage4/R2 |

The v52 `G²` vs `exp(-2tL)` specification note still applies; `G²=G(GZ)` is
the implemented definition.
