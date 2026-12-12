# Issue #1078 run log

| step | command | evidence |
|---|---|---|
| Stage2 start | `stage2_start TIGER_2018_graphrecip_v33fix_l3target_rq` | run `stage2_8db7250a2a124f0285c8f9077df7f4c7` |
| Stage2 complete | 1000 epochs, exit 0 | `STAGE2_EVIDENCE.json`, collision 0.0458577 |
| SID record | `stage2_layers.py` | `STAGE2_LAYERS.json`, `stage2_metrics/487bf7...json` |
| Stage3 start | `stage3_start --item-sids .../item_sids.json` | pid 7859, gate passed |
