# Issue #1080 run log

| step | command | result |
|---|---|---|
| tree copy | `cp -a euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq TIGER_2018_graphrecip_v34_l3guard_rq` | baseline copy |
| target build | direct `v34_l3guard.build_targets` g=0/c=0/ON | `TARGET_RESIDUAL.json` |
| tests | `pytest tests -q` | 80 passed |
| schedule smoke | actual model, epochs 499/500 | `EXPORT_SMOKE.json` |
| training | not run | forbidden by #1080 |
