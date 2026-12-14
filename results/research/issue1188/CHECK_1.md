# Issue #1188 checks

| requirement | evidence |
|---|---|
| zero-curvature edges retained | `forman_curvature` keeps `F=0`; `test_zero_curvature_edge_is_retained_and_counted` |
| triangle + zero curvature bitwise T0 | `test_all_zero_curvature_differences_are_bitwise_t0` |
| host skipif | `test_graphrecip.py` pytestmark |
| no unused SECOND_ORDER metadata | target identity has no `second_order` |
| target SHA/digest regenerated | `TARGET_MANIFEST.json` |
| #1186 phantom path removed | `issue1186/MODULE_CHECKS.json` |
| full v64 suite | `80 passed in 62.55s` |
| training/eval forbidden | not run |
