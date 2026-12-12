# Issue #1077 run log

| step | command | result |
|---|---|---|
| tree copy | `cp -a euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq TIGER_2018_graphrecip_v33fix_l3target_rq` | 28 files |
| module build | `python3.9` direct `build_targets(g=0/0.1)` | see `TARGET_RESIDUAL.json` |
| tests | `python3.9 -m pytest tests -q` | 77 passed |
| export smoke | `EXPORT_SMOKE.json` script | round-trip true |
| training | not run | forbidden by #1077 |

No Stage2, SID export, Stage3, Stage4, R2, replay or second seed was run.
