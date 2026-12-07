# Issue #800 report — K_geo v13 graphrecip full Stage2/3/4 run (locked `4d8bf350b0`)

Generation: `results/stage3_T5Train/TIGER_2018_graphrecip_geokernel_v13_rq/logs/Amazon_2018_Instruments/Dec-07-2026_14-56-30`
Stage2 run: `stage2_6020f4904b3d4e95af6906a7545115f7` (exit 0, 4-rank, per-rank 1024, global 4096, 1000 epochs)
Result: **2,186 / 24,772 hits, Recall@10 = 0.08824479250766995** — **FAIL** the #719 three-run mean
`2,234.33` (−48.33) and below v9 #772 (`2,266`, −80).

## C1 lock

| item | value |
|---|---|
| tree diff vs `4d8bf350b0` | 0 files |
| `model/*.py` vs `graphcoord/TIGER_2018_graphrecip_rq` | byte-identical (4/4) |
| frozen target | `results/research/issue799/graphrecip_geokernel_v13_coords.npz`, sha256 `0cdccbb0e0cc82b9b3b6de729a1deb8358db34b680cb18080a5c83891e45a4d8` = sidecar |

## C2 Stage2 (clean MCP dispatch, `launch`)

| item | value |
|---|---|
| run id | `stage2_6020f4904b3d4e95af6906a7545115f7` |
| protocol | world 4, per-rank 1024, accumulation 1, global 4096, 1000 epochs, seed 42, KMeans `random_state=42`, exit 0 |
| source digest | `e7d0f23f7a839ac6bade167a4e6ca4ecb981d27dd248554534bfbaef18e3f96d` |
| SID | sha256 `22c60ef3ba31099b0995d81eabd8c152e18148616f1fc69073676f4bfce161ad` |
| checkpoint | sha256 `24d5e9040f44b12d062ccdb30a0efb720d5520e7b1baffe63e2b1ab25cf338aa` |
| L1 / L2 / L3 collision | 0.9753073977 / 0.3708929651 / **0.0479741988** |
| occupancy | [245, 256, 256]; distinct L2 6,242; distinct trigrams 9,446 |
| `l1_hard_er` | **18.5577610601** (non-null) |
| P / N / C | 0.1119813 / 0.0060342 / 1.6777630 bits |
| L3 refinement gain | 0.8724490441 bits |
| kernel audit | min 0.1401, q50 0.7771, max 1.2291, mean 0.7194, damped 0.9807; max abs drift **0.0** |
| canonical record | `results/stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v13_rq/stage2_metrics/22c60ef3….json` |

## C3 SID gate

`allow=true`: collision `0.0479741988 < 0.40`; quantisation error `0.0672292865` in band
`[0.035, 0.100]`; effective rank `4.6883035 < 8.0`; no warnings (`C3_SID_QUALITY.json`).

## C4 Stage3 (clean MCP 4-rank DDP, in-test trace)

| item | value |
|---|---|
| generation | `Dec-07-2026_14-56-30` |
| protocol | world 4, batch 1024/rank (global 4096), 150/150 epochs, seed 42, beam 20, `NO_EVAL=True`, `SKIP_TEST=False` |
| hits / rows | **2,186 / 24,772** |
| Recall@10 | **0.08824479250766995** |
| Recall@5 | 0.07100758921362829 |
| NDCG@10 | 0.06580531416578575 |
| `rank_mismatches` | **0** |
| sid sha256 | `22c60ef3ba31099b0995d81eabd8c152e18148616f1fc69073676f4bfce161ad` |
| stage2 checkpoint sha256 | `24d5e9040f44b12d062ccdb30a0efb720d5520e7b1baffe63e2b1ab25cf338aa` |
| stage3 checkpoint sha256 | `2977bc8679e21525a5ff19f8b8145aeea8550c8ec738f9660fe8af38f7c1a75e` |
| archive binding sha256 | `a92a02d742bf326487ac30e2e78d46828a3aaf312049ffe37f078000c32ed1c5` |
| merged trace sha256 | `68fab9aa6306d606da393f962569d5ef19963efa08687b0eabdcf94d5b59b2e8` |
| trace files | `decode_trace.npz`, `decode_trace_manifest.json`, `decode_trace_table.csv` (+`.meta.json`), 4 rank shards + 4 prediction shards |
| independent reduction | `match=true` for R@5/R@10/NDCG@5/NDCG@10; SID-chain cross-check `PASS` |

## C5 Stage4 + R2

- Stage4 audit `audit_20261207T040639Z.json`: `verdict=PASS`, `archive_ready=true`, `issues=[]`, mode `four-rank`.
- R2: `r2:genrec/414/` (52 files, six-piece layout), ledger updated — see `R2_UPLOAD.log`.

## C6 Comparison (same 24,772 rows)

| reference | hits | Δ hits | gained | lost |
|---|---|---|---|---|
| baseline seed A (#719) | 2,104 | +82 | 399 | 317 |
| baseline seed B | 2,227 | −41 | 354 | 395 |
| baseline seed C | 2,372 | −186 | 331 | 517 |
| mean (#719) | **2,234.33** | **−48.33** | — | — |
| stage1 #729 | 2,282 | −96 | 319 | 415 |
| v9 #772 | **2,266** | **−80** | 326 | 406 |
| v8 #768 | 2,163 | +23 | 354 | 331 |
| v7 #766 | 2,164 | +22 | 345 | 323 |
| base_rq | 2,093 | +93 | 780 | 687 |
| R2 163 (graphcoord) | 2,550 | −364 | 316 | 680 |
| R2 123 (beh) | 2,566 | −380 | 519 | 899 |

First-loss: L1 12,853 · L2 7,691 · L3 1,354 · full-SID 688. Conditional `L2|L1 = 0.35473`,
`L3|L2 = 0.67975`. Zero-hit share: L1 0.5189, L2 0.8295, L3 0.8842, full 0.9118.

Reading (negative): the migrated v13 envelope's heavy damping (98.07% of reciprocal edges, mean
`0.7194` against v9's `1.0706`) removes L1 signal — first-loss L1 rises to 12,853 while L2 still
improves slightly (`L2|L1 0.35473`). Net: 2,186 hits, 48 below the #719 mean and 80 below v9. The
single frozen run is the verdict; no rerun, no tuning, no seed change.
