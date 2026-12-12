# Issue #1123b whitebox review

## Verdict: PASS (first stage only)

| requirement | result | evidence |
|---|---|---|
| 235 components / sizes 2,052 | PASS | identity `components=235`; `component_sizes` |
| `P0_C` zero mode defined as `D^1/2 1` | PASS | `_zero_mode_matrix`, no uniform mean |
| `P0 Z' == P0 Z` (<1e-10) | PASS | error `2.439456e-14` |
| after-standardize P0 error recorded | PASS | `2.411960e-14` |
| `beta=0` is Phase 1 bitwise | PASS | `test_zero_mode_projection_and_beta_zero_are_identity` |
| old `(1-beta)mu+beta H` fails regression | PASS | `test_old_uniform_mean_formula_fails_regression` |
| per-component `H_t` symmetric/PSD/finite | PASS | `test_every_component_heat_is_symmetric_psd_and_finite` |
| beta in `[0,1)` | PASS | min 0, max 1/3 |
| kappa=0 gate Phase 1 bitwise | PASS | `test_zero_gate_is_bitwise_phase1` |
| target rank 32 / valid 2,052 | PASS | rank 32, valid 2,052 |
| target SHA/digest | PASS | `a89e8ef2...` / `4e7792ee...` |
| A/L bytes unchanged | PASS | graph SHA `21307d05...` |
| model 4/4; codebook 256 | PASS | hashes and `CODEBOOK_SIZE` |
| stale tree identity removed | PASS | `assert not (TREE / target_identity.json).exists()` |
| source scan no W⊙K/new edges | PASS | `test_source_scan_has_no_wk_or_graph_construction` |
| full tree tests | PASS | **71 passed** |
| no training | PASS | no Stage2/SID/Stage3/Stage4/R2 |
