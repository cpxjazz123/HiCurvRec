# Issue #1079 run log

| step | command | result |
|---|---|---|
| c=0 build | direct `build_targets(c=0, gain=0.1)` | `ZERO_CURVATURE.json` |
| candidate tests | `pytest tests -q` | 77 passed |
| frozen target | `issue956/graphrecip_k64_base_coords.npz` | unchanged |
| training | not run | forbidden by #1079 |
