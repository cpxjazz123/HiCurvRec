# Issue #1163 check log

| check | evidence | result |
|---|---|---|
| logs tracked | `git ls-files` | both `.log` files present |
| v61 tests | `tests/pytest_v61.log` | 81 passed |
| identity tests | `pytest_stage2_identity.log` | 14 passed |
| lambda2 semantics | `target_identity.json` | true `lambda2=0.0`; second-largest 2.0 |
| components | `target_identity.json` | 235 / 1,456 |
| heat upper bound | `test_heat_upper_bound_gate_rejects_curvature_overshoot` | pass |
| graph skipif | `test_v61_l3diff.py` | host asset guarded |
| plain export rejection | `test_plain_get_indices_export_is_rejected_by_frozen_prefix_gate` | pass |
| target `.npz` | SHA | `7d10e4b7...` unchanged |
| training | none | no Stage2/SID/Stage3/Stage4/R2 |
