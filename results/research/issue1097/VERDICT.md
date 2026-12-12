# Issue #1097 verdict - COMPLETED

| defect | fix | evidence | status |
|---|---|---|---|
| D1 gate checked 4-vector, not node c | gate uses `node_curvature(calibration)`; zero-node-scalar path bitwise | `test_gate_uses_node_scalar_zero` | PASS |
| D2 gate=1 used k32 SVD | gate=1 uses `k64_coords.build_arrays` | `test_k64_construction_matches_phase1_target`; `svd_k=64` | PASS |
| D3 K diagonal nonzero by formula | `edge_kernel` sets `K_ii=0`, validates off-diagonal | `test_kernel_diagonal_explicit_zero` | PASS |
| candidate tests | 79 passed | `pytest_candidate.log` | PASS |
| DDP gloo | `DDP_OK world=4` | `ddp_smoke.log` | PASS |
| model 4/4 | `model_files_equal=true` | `BASELINE_MANIFEST.json` | PASS |
| no training/Stage2... | none | run log | PASS |

The v39 mechanism/formula remains unchanged; only the three implementation
defects are corrected.
