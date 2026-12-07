# Issue #806 run log — v15 graphrecip full Stage2/3/4 (locked `7ef58419ec`)

| time (local) | step | outcome |
|---|---|---|
| 16:12 | C1 lock: tree diff vs `7ef58419ec`, model zero diff, target sha | 0 files; 4/4 identical; `cb0b1963…` = sidecar |
| 16:17:26 | `stage2_start` dispatched `stage2_34201dbe888d4edea0cf07380adeca9b` | smoke PASS, 4-rank launch |
| 16:19 | Stage2 complete | exit 0, 1000/1000 epochs, global 4096, SID `69e74ccc…`, checkpoint `9fab17c1…` |
| 16:19 | `stage2_metrics.py` | collisions `0.975005/0.381274/0.049688`, `l1_hard_er 17.92756`, P/N `0.110568/0.006168`, kernel drift `0.0` |
| 16:19 | `sid_quality` gate | `allow=true`, collision 0.0496876, quant error 0.0641832, effective rank 4.06642 |
| 16:19:35 | `stage3_start` | 4-rank DDP, archive binding `397239b5…` |
| 16:22:37 | Stage3 generation start | 150 epochs in ~460 s |
| 16:31 | training end; test + trace + merge | hits 2,165 / 24,772, `rank_mismatches=0`, merge `b09da7eb…` |
| 16:31:37 | Stage4 audit | `verdict=PASS`, `archive_ready=true`, `issues=[]` (`audit_20261207T053137Z.json`) |
| 16:31 | analysis + replay | `STAGE3_ANALYSIS.json` FAIL (2,165 ≤ 2,234.33); reduction `match=true`; SID-chain `PASS` |
| 16:32 | R2 upload | six-piece archive, ledger updated |
| 16:40 | commit + push, close issue | pending |

Commands:

```
mcp stage2_start {"source_dir": "TIGER_2018_graphrecip_geokernel_v15_rq"}
mcp stage3_start {"item_sids": "results/stage2_RQ-VAE/_runs/stage2_34201dbe888d4edea0cf07380adeca9b/TIGER_2018_graphrecip_geokernel_v15_rq/result/item_sids.json"}
$PY results/research/issue806/stage2_metrics.py stage2_34201dbe888d4edea0cf07380adeca9b
$PY tools/research/stage2/sid_quality.py <run>/result/item_sids.json
$PY results/research/issue806/analyze_stage3.py
$PY results/research/issue806/replay_reduction.py
$PY results/research/issue139/upload_stage3.py TIGER_2018_graphrecip_geokernel_v15_rq --note "issue806 K_geo v15 graphrecip, 2165 hits, gate 2234.33 FAIL"
mcp stage4_audit {"arm": "TIGER_2018_graphrecip_geokernel_v15_rq", "include_passing": true}
```

`PY = /home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9`; Stage3 uses the project
`genrec_env` (3.10) through the generated MCP harness.
