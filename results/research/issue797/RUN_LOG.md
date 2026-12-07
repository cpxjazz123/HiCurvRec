# Issue #797 run log — v13 graphm3 full Stage2/3/4 (locked `dccc6ffd58`)

| time (local) | step | outcome |
|---|---|---|
| 14:05 | C1 lock: tree diff vs `dccc6ffd58`, model zero diff, target sha | 0 files; 4/4 identical; `d9ae3212…` = sidecar |
| 14:07:19 | `stage2_start` (MCP) dispatched `stage2_0e4e2b77ba4d4d65944b4f253a4ee91f` | smoke PASS (entry 254/246/248, collision 0.0901), 4-rank launch |
| 14:08:44 | Stage2 complete | exit 0, 1000/1000 epochs, global 4096, SID `413609db…`, checkpoint `32b5e3c5…` |
| 14:08 | `stage2_metrics.py` (before reading Stage3 scores) | collision `0.975912/0.437714/0.079319`, `l1_hard_er 13.17249`, P/N `0.089738/0.006813`, kernel drift `0.0` |
| 14:09 | `sid_quality` gate | `allow=true`, collision 0.0793187, quant error 0.0591661, effective rank 4.04618 |
| 14:10:14 | `stage3_start` (MCP) | warm daemon ready, 4-rank DDP, archive binding `baa1ce71…` |
| 14:15:35 | Stage3 training epoch 1 (`Dec-07-2026_14-15-35`) | 150 epochs in ~506 s |
| 14:24:20 | training end; test + trace + merge | hits 2,344 / 24,772, `rank_mismatches=0`, merge `26a8228a…` |
| 14:25:57 | generation complete | `test_final.json`, `decode_trace.npz`, manifest, table, predictions |
| 14:26:22 | Stage4 audit | `verdict=PASS`, `archive_ready=true`, `issues=[]` (`audit_20261207T032622Z.json`) |
| 14:26 | analysis + replay | `STAGE3_ANALYSIS.json` PASS (2,344 > 2,301.33); independent reduction `match=true`; SID-chain `PASS` |
| 14:27 | R2 upload | six-piece archive `r2:genrec/413/` (52 files), ledger updated |
| 14:30 | commit + push, close issue | pending |

Commands (exact):

```
mcp stage2_start {"source_dir": "TIGER_2018_graphm3_geokernel_v13_rq"}
mcp stage3_start {"item_sids": "results/stage2_RQ-VAE/_runs/stage2_0e4e2b77ba4d4d65944b4f253a4ee91f/TIGER_2018_graphm3_geokernel_v13_rq/result/item_sids.json"}
$PY results/research/issue797/stage2_metrics.py stage2_0e4e2b77ba4d4d65944b4f253a4ee91f
$PY tools/research/stage2/sid_quality.py <run>/result/item_sids.json
$PY results/research/issue797/analyze_stage3.py
$PY results/research/issue797/replay_reduction.py
$PY results/research/issue139/upload_stage3.py TIGER_2018_graphm3_geokernel_v13_rq --note "issue797 K_geo v13 graphm3, 2344 hits, gate 2301.33 PASS"
mcp stage4_audit {"arm": "TIGER_2018_graphm3_geokernel_v13_rq", "include_passing": true}
```

`PY = /home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9`; Stage3 runs with the project
`genrec_env` (3.10) through the generated MCP harness.
