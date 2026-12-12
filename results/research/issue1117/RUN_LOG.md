# Issue #1117 run log

| step | action | result |
|---|---|---|
| Stage2 | MCP `stage2_start`, single GPU, 1000 epochs | run `stage2_83786a1236f44e868db5901d271e4f45` completed |
| Stage2 evidence | completion/export/metrics/binding | SID `475fdfbe...`, collision 0.043439 |
| Stage3 | MCP `stage3_start`, single GPU, 150 epochs, beam 20, COUNT_ONLY | variant `TIGER_2018_graphrecip_v47_curvspec_rq` |
| Stage3 monitoring | `stage3_status` <=60 s | 150/150, no error markers |
| final test | `test_final.json` | full 1,845; recall@10 0.074479 |
| provenance | SID/checkpoint/export/binding rehash | changed=0 |
| boundary | no Stage4/R2/replay/multi-seed | respected |
