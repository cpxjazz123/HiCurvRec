# Issue #1115 run log

| step | action | result |
|---|---|---|
| Stage2 | MCP `stage2_start`, single GPU, 1000 epochs | `stage2_fc1412f687d744b094e55a3140a32c96` completed |
| Stage2 evidence | completion/export/metrics/binding | SID `3f7f47d6...`, collision 0.043741 |
| Stage3 | MCP `stage3_start`, single GPU, 150 epochs, beam 20, COUNT_ONLY | variant `TIGER_2018_graphrecip_v46_curvtime_rq` |
| Stage3 monitoring | `stage3_status` <=60 s | 150/150, no error markers |
| final test | `test_final.json` | full 1,727; recall@10 0.069716 |
| provenance | SID/checkpoint/export/binding rehash | changed=0 |
| boundary | no Stage4/R2/replay/multi-seed | respected |
