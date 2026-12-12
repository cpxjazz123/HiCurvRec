# Issue #1082 run log

| step | command | result |
|---|---|---|
| tree copy | baseline -> `TIGER_2018_graphrecip_v35_l1gate_l3_rq` | 2 changed, 4 added, 0 removed |
| target/L1 | direct `v35_gate` + `v26_l1assign` build | `TARGET_L1.json` |
| tests | `pytest tests -q` | 80 passed |
| export smoke | actual V26.RQVAE | `EXPORT_SMOKE.json` |
| training | not run | forbidden by #1082 |
