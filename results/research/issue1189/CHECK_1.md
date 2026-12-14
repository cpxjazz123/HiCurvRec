# Issue #1189 checks

| requirement | evidence |
|---|---|
| no `build_target` curvature override | `v64_target.build_target` signature/body |
| identity uses real formula | target manifest/digest |
| unused `SECOND_ORDER` removed | source grep; only compatibility NPZ field remains |
| real graph zero-flow tests | `C5` cycle and `K4` in `test_v64_forman.py` |
| `F=0` edge test | `test_zero_curvature_edge_in_triangle_keeps_full_gradient_truth` |
| canonical logs | `pytest_full.txt`, `pytest_v64_forman.txt` |
| full suite | `80 passed in 62.55s` |
| training/eval forbidden | not run |
