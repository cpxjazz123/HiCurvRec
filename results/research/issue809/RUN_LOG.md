# Issue #809 run log — v16 graphrecip full Stage2/3/4 (locked `fe6a06c261`)

| time (local) | step | outcome |
|---|---|---|
| 16:52 | C1 lock: tree diff vs `fe6a06c261`, model zero diff, target sha | 0 files; 4/4 identical; `b70ebfa1…` = sidecar |
| 16:52:26 | `stage2_start` dispatched `stage2_b8ff9245354641f2871dd5df26d3ac67` | smoke PASS, 4-rank launch |
| 16:55 | Stage2 complete | exit 0, 1000/1000 epochs, global 4096, SID `13942a94…`, checkpoint `339897b4…` |
| 16:55 | `stage2_metrics.py` | collisions `0.974803/0.366761/0.042129`, `l1_hard_er 19.60207`, P/N `0.112668/0.005748`, kernel drift `0.0` |
| 16:55 | `sid_quality` gate | `allow=true`, collision 0.0421286, quant error 0.0781716, effective rank 6.64045 |
| 16:55:50 | `stage3_start` | 4-rank DDP, archive binding `2238a7d6…` |
| 16:59:08 | Stage3 generation start | 150 epochs in ~505 s |
| 17:11 | training end; test + trace + merge | hits 2,234 / 24,772, `rank_mismatches=0`, merge `5c2bea03…` |
| 17:12:01 | Stage4 audit | `verdict=PASS`, `archive_ready=true`, `issues=[]` (`audit_20261207T061201Z.json`) |
| 17:12 | analysis + replay | `STAGE3_ANALYSIS.json` FAIL (2,234 ≤ 2,234.33, −0.33); reduction `match=true`; SID-chain `PASS` |
| 17:13 | R2 upload | six-piece archive `r2:genrec/418/` (52 files), ledger updated |
| 17:20 | commit + push, close issue | pending |

Commands:

```
mcp stage2_start {"source_dir": "TIGER_2018_graphrecip_geokernel_v16_rq"}
mcp stage3_start {"item_sids": "results/stage2_RQ-VAE/_runs/stage2_b8ff9245354641f2871dd5df26d3ac67/TIGER_2018_graphrecip_geokernel_v16_rq/result/item_sids.json"}
$PY results/research/issue809/stage2_metrics.py stage2_b8ff9245354641f2871dd5df26d3ac67
$PY tools/research/stage2/sid_quality.py <run>/result/item_sids.json
$PY results/research/issue809/analyze_stage3.py
$PY results/research/issue809/replay_reduction.py
$PY results/research/issue139/upload_stage3.py TIGER_2018_graphrecip_geokernel_v16_rq --note "issue809 K_geo v16 graphrecip, 2234 hits, gate 2234.33 FAIL(-0.33)"
mcp stage4_audit {"arm": "TIGER_2018_graphrecip_geokernel_v16_rq", "include_passing": true}
```

`PY = /home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9`; Stage3 uses the project
`genrec_env` (3.10) through the generated MCP harness.
