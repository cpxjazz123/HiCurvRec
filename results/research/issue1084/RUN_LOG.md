# Issue #1084 run log

| step | command | result |
|---|---|---|
| tree copy | baseline -> `TIGER_2018_graphrecip_v36_l3bias_rq` | 3 changed, 3 added, 0 removed |
| target/context | direct `v36_l3bias` build | `TARGET_L3BIAS.json` |
| tests | `pytest tests -q` | 75 passed |
| export smoke | actual V26.RQVAE with L1+L3 wrappers | `EXPORT_SMOKE.json` |
| training | not run | forbidden by #1084 |
