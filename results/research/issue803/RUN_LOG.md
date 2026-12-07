# Issue #803 run log — v14 graphrecip full Stage2/3/4 (locked `270694c8e3`)

| time (local) | step | outcome |
|---|---|---|
| 15:32 | C1 lock: tree diff vs `270694c8e3`, model zero diff, target sha | 0 files; 4/4 identical; `61032662…` = sidecar |
| 15:33 | `stage2_start` dispatched `stage2_e01eeb79ef2743de8b9c62da732108d7` | smoke PASS, 4-rank launch |
| 15:36 | Stage2 complete | exit 0, 1000/1000 epochs, global 4096, SID `8946d3e6…`, checkpoint `5ca66c17…` |
| 15:36 | `stage2_metrics.py` | collisions `0.975408/0.349325/0.041121`, `l1_hard_er 19.37736`, P/N `0.110770/0.005716`, kernel drift `0.0` |
| 15:36 | `sid_quality` gate | `allow=true`, collision 0.0411207, quant error 0.0649662, effective rank 4.41219 |
| 15:37:00 | `stage3_start` | 4-rank DDP, archive binding `bf58b292…` |
| 15:40:09 | Stage3 generation start | 150 epochs in ~505 s |
| 15:48:30 | training end; test + trace + merge | hits 2,191 / 24,772, `rank_mismatches=0`, merge `7d243049…` |
| 15:49 | generation complete | `test_final.json`, `decode_trace.npz`, manifest, table, predictions |
| 15:49:18 | Stage4 audit | `verdict=PASS`, `archive_ready=true`, `issues=[]` (`audit_20261207T044918Z.json`) |
| 15:49 | analysis + replay | `STAGE3_ANALYSIS.json` FAIL (2,191 ≤ 2,234.33); reduction `match=true`; SID-chain `PASS` |
| 15:50 | R2 upload | six-piece archive, ledger updated |
| 15:55 | commit + push, close issue | pending |

Commands:

```
mcp stage2_start {"source_dir": "TIGER_2018_graphrecip_geokernel_v14_rq"}
mcp stage3_start {"item_sids": "results/stage2_RQ-VAE/_runs/stage2_e01eeb79ef2743de8b9c62da732108d7/TIGER_2018_graphrecip_geokernel_v14_rq/result/item_sids.json"}
$PY results/research/issue803/stage2_metrics.py stage2_e01eeb79ef2743de8b9c62da732108d7
$PY tools/research/stage2/sid_quality.py <run>/result/item_sids.json
$PY results/research/issue803/analyze_stage3.py
$PY results/research/issue803/replay_reduction.py
$PY results/research/issue139/upload_stage3.py TIGER_2018_graphrecip_geokernel_v14_rq --note "issue803 K_geo v14 graphrecip, 2191 hits, gate 2234.33 FAIL"
mcp stage4_audit {"arm": "TIGER_2018_graphrecip_geokernel_v14_rq", "include_passing": true}
```

`PY = /home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9`; Stage3 uses the project
`genrec_env` (3.10) through the generated MCP harness.
