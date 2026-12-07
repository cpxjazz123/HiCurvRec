# Issue #800 run log — recip v13 full Stage2/3/4 (locked `4d8bf350b0`)

| time (local) | step | outcome |
|---|---|---|
| 14:44 | C1 lock: tree diff vs `4d8bf350b0`, model zero diff, target sha | 0 files; 4/4 identical; `0cdccbb0…` = sidecar |
| 14:45:56 | `stage2_start` dispatched `stage2_6020f4904b3d4e95af6906a7545115f7` | smoke PASS, 4-rank launch |
| 14:50 | Stage2 complete | exit 0, 1000/1000 epochs, global 4096, SID `22c60ef3…`, checkpoint `24d5e904…` |
| 14:50 | `stage2_metrics.py` | collisions `0.975307/0.370893/0.047974`, `l1_hard_er 18.55776`, P/N `0.111981/0.006034`, kernel drift `0.0` |
| 14:51 | `sid_quality` gate | `allow=true`, collision 0.0479742, quant error 0.0672293, effective rank 4.68830 |
| 14:51:04 | `stage3_start` | 4-rank DDP, archive binding `a92a02d7…` |
| 14:56:30 | Stage3 generation start | 150 epochs in ~484 s |
| 15:05:30 | training end; test + trace + merge | hits 2,186 / 24,772, `rank_mismatches=0`, merge `68fab9aa…` |
| 15:06 | generation complete | `test_final.json`, `decode_trace.npz`, manifest, table, predictions |
| 15:06:39 | Stage4 audit | `verdict=PASS`, `archive_ready=true`, `issues=[]` (`audit_20261207T040639Z.json`) |
| 15:07 | analysis + replay | `STAGE3_ANALYSIS.json` FAIL (2,186 ≤ 2,234.33); reduction `match=true`; SID-chain `PASS` |
| 15:07 | R2 upload | six-piece archive, ledger updated |
| 15:15 | commit + push, close issue | pending |

Commands:

```
mcp stage2_start {"source_dir": "TIGER_2018_graphrecip_geokernel_v13_rq"}
mcp stage3_start {"item_sids": "results/stage2_RQ-VAE/_runs/stage2_6020f4904b3d4e95af6906a7545115f7/TIGER_2018_graphrecip_geokernel_v13_rq/result/item_sids.json"}
$PY results/research/issue800/stage2_metrics.py stage2_6020f4904b3d4e95af6906a7545115f7
$PY tools/research/stage2/sid_quality.py <run>/result/item_sids.json
$PY results/research/issue800/analyze_stage3.py
$PY results/research/issue800/replay_reduction.py
$PY results/research/issue139/upload_stage3.py TIGER_2018_graphrecip_geokernel_v13_rq --note "issue800 K_geo v13 graphrecip, 2186 hits, gate 2234.33 FAIL"
mcp stage4_audit {"arm": "TIGER_2018_graphrecip_geokernel_v13_rq", "include_passing": true}
```

`PY = /home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9`; Stage3 uses the project
`genrec_env` (3.10) through the generated MCP harness.

## Post-close correction (2026-12-07 15:36)

The first `replay_reduction.py` carried the `issue797` ARM (`graphm3 v13`) and output paths by copy
mistake, so the independent reduction and SID-chain check had read the m3 generation. Fixed to
`TIGER_2018_graphrecip_geokernel_v13_rq` with `issue800/` output paths; rerun on generation
`Dec-07-2026_14-56-30` reproduces `hits10 = 2186`, `reduction_match = true`, and the SID-chain check
against the actual SID `22c60ef3…` (distinct trigrams 9,446; distinct L2 6,242; collision 0.047974;
refinement 0.872449) is `PASS`. The headline `analyze_stage3.py` result was always on the correct
generation; only the independent-reduction receipt was regenerated.
