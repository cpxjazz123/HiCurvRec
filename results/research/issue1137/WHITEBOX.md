# Issue #1137 white-box checklist

| Requirement | Evidence | Status |
|---|---|---|
| Standard `F=4-d_i-d_j+3T` | `formanstd.edge_curvatures`; 8-graph truth table | PASS |
| Old `2-T` regression fails | `test_two_minus_triangles_regression_would_fail` | PASS |
| Signed `Fhat`; no `|F|` collapse | `Fhat=F/mean|F|`; identity signed min/max/mean | PASS |
| `t_C` varies by component | min `0.3380877`, max `1.0`, var `0.0018449` | PASS |
| `beta_C in [0,1)` | max `0.5258308`, min `0` | PASS |
| `L` symmetric/PSD; `H_t` symmetric PSD; `H_t 1=1` | `test_heat_matrix_and_zero_mode` | PASS |
| `P0=11^T/n`; `P0 Z'=P0 Z` | errors `2.37e-15` / `3.55e-15` | PASS |
| `beta=0` component bitwise Phase1 | `test_beta_zero_component_is_bitwise_phase1` | PASS |
| Zero-gate bitwise Phase1 | `test_zero_gate_is_bitwise_phase1` | PASS |
| 235 components / valid 2,052 / rank 32 | identity | PASS |
| `model/*.py` 4/4 | byte compare | PASS |
| codebook 256/256/256 | base trainer constants | PASS |
| no `W⊙K`/edge update/graph build | source scan and diff | PASS |
| edge degree separability gate | `rho=-0.966963` -> FAIL | **FAIL** |
| moved coverage >=5% | `1,576/2,052 = 76.80%` | PASS |
| rank gate coverage <=5% | `3.31%` (scope: components >=8 nodes) | PASS |
| endpoint training boundary | no Stage2/SID/Stage3/Stage4 | PASS |
