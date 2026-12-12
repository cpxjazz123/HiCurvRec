# Issue #1123 whitebox review

## Verdict: PASS (first stage only)

| requirement | result | evidence |
|---|---|---|
| 235 component identification | PASS | identity `components=235`, sizes sum 2,052 |
| every `H_t^C` symmetric/PSD/finite | PASS | `test_every_component_heat_is_symmetric_psd_and_finite` |
| beta in `[0,1)` | PASS | min `0.0`, max `0.3333333333`, mean `0.0090739807` |
| zero-mode mean block active | PASS | `test_zero_beta_is_active_component_mean` |
| `beta=0` identity = component mean | PASS | same test, all rows equal `mu_C` |
| kappa=0 gate bitwise Phase 1 | PASS | `test_zero_gate_is_bitwise_phase1` |
| target rank 32 / valid 2,052 | PASS | rank 32, valid 2,052 |
| target SHA/digest | PASS | `71466f04...` / `d7c01be6...` |
| A/L bytes unchanged | PASS | graph SHA `21307d05...`; no asset writes |
| model 4/4 | PASS | model files byte-identical to frozen base |
| codebook 256 | PASS | `CODEBOOK_SIZE=(256,256,256)` |
| source scan no W⊙K/new edges | PASS | `test_source_scan_has_no_wk_or_graph_construction` |
| no training | PASS | no Stage2/SID/Stage3/Stage4/R2 invocation |
| full tree tests | PASS | `70 passed` |

## Component note

223 of 235 components have `beta=0` (dyads/small components with zero mean
curvature mass); their target rows are exactly the active component mean. The
largest components carry nonzero beta (max 1/3). This is the intended active
zero-mode anchor, not a dropped block.
