# Issue #1119 run log

| step | action | result |
|---|---|---|
| Stage2 | MCP `stage2_start`, single GPU, 1000 epochs | run `stage2_01eeef9979614db28575a18d7a3f5a86` completed |
| Stage2 evidence | completion/export/metrics/binding | SID `01c8e0bf...`, collision 0.042532 |
| Stage3 | MCP `stage3_start`, single GPU, 150 epochs, beam 20, COUNT_ONLY | variant `TIGER_2018_graphrecip_v48_modesigned_rq` |
| Stage3 monitoring | `stage3_status` | 150/150, no error markers |
| final test | `test_final.json` | full 1,802; recall@10 0.072743 |
| provenance | SID/checkpoint/export/binding rehash | changed=0 |
| boundary | no Stage4/R2/replay/multi-seed | respected |
