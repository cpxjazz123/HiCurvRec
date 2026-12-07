# Issue #806 report — K_geo v15 graphrecip full Stage2/3/4 run (locked `7ef58419ec`)

Generation: `results/stage3_T5Train/TIGER_2018_graphrecip_geokernel_v15_rq/logs/Amazon_2018_Instruments/Dec-07-2026_16-22-37`
Stage2 run: `stage2_34201dbe888d4edea0cf07380adeca9b` (exit 0, 4-rank, per-rank 1024, global 4096, 1000 epochs)
Result: **2,165 / 24,772 hits, Recall@10 = 0.08739706119812692** — **FAIL** the #719 three-run mean
`2,234.33` (−69.33); −26 vs v14 (#803, 2,191), −21 vs v13 (#800, 2,186), −101 vs v9 (#772, 2,266).

## C1 lock

| item | value |
|---|---|
| tree diff vs `7ef58419ec` | 0 files |
| `model/*.py` vs `graphcoord/TIGER_2018_graphrecip_rq` | byte-identical (4/4) |
| frozen target | `results/research/issue805/graphrecip_geokernel_v15_coords.npz`, sha256 `cb0b19637ae8c11a7cdb0f579b2547aab51a188e6c0f5bac37301110d153e750` = sidecar |

## C2 Stage2 (clean MCP dispatch, `launch`)

| item | value |
|---|---|
| run id | `stage2_34201dbe888d4edea0cf07380adeca9b` |
| protocol | world 4, per-rank 1024, accumulation 1, global 4096, 1000 epochs, seed 42, KMeans `random_state=42`, exit 0 |
| source digest | `57695b5a83f539eb7aba409be4c83ec1287ea86086c8f0f900f4ccafaa7e4092` |
| SID | sha256 `69e74cccd902e6600648b4e56ff9419432bfc6143470efcbce36dbce576aafbe` |
| checkpoint | sha256 `9fab17c1577b5d95a3548b83a55d2b68311615a195ef3239b1d4d10ec397138c` |
| L1 / L2 / L3 collision | 0.9750050393 / 0.3812739367 / **0.0496875630** |
| occupancy | [248, 256, 256]; distinct L2 6,139; distinct trigrams 9,429 |
| `l1_hard_er` | **17.9275583874** (non-null) |
| P / N / C | 0.1105684 / 0.00616751 / 1.1990070 bits |
| L3 refinement gain | 0.8968814797 bits |
| kernel audit | min 0.6186, q50 0.9891, max 1.3412, mean 0.9818, enhanced 0.4939; max abs drift **0.0** |
| canonical record | `results/stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v15_rq/stage2_metrics/69e74ccc….json` |

## C3 SID gate

`allow=true`: collision `0.0496875630 < 0.40`; quantisation error `0.0641831804` in band
`[0.035, 0.100]`; effective rank `4.0664231 < 8.0`; no warnings (`C3_SID_QUALITY.json`).

## C4 Stage3 (clean MCP 4-rank DDP, in-test trace)

| item | value |
|---|---|
| generation | `Dec-07-2026_16-22-37` |
| protocol | world 4, batch 1024/rank (global 4096), 150/150 epochs, seed 42, beam 20, `NO_EVAL=True`, `SKIP_TEST=False` |
| hits / rows | **2,165 / 24,772** |
| Recall@10 | **0.08739706119812692** |
| Recall@5 | 0.07133053447440658 |
| NDCG@10 | 0.06524421070498729 |
| `rank_mismatches` | **0** |
| sid sha256 | `69e74ccc…` |
| stage2 checkpoint sha256 | `9fab17c1…` |
| stage3 checkpoint sha256 | `596148f2c09768f65389386d877587da7545697b4ce511f9bba0ff0608056c25` |
| archive binding sha256 | `397239b5feee4a6e73ac65aeb51ecae9c382d1a7245ca624e897b0e42ffd5d1b` |
| merged trace sha256 | `b09da7ebf58a04d6d99ef8f4ce315e8d5470b23232be107b46a354f31c166c28` |
| trace files | `decode_trace.npz`, `decode_trace_manifest.json`, `decode_trace_table.csv` (+`.meta.json`), 4 rank shards + 4 prediction shards |
| independent reduction | `match=true` (hits 2,165); SID-chain cross-check `PASS` |

## C5 Stage4 + R2

- Stage4 audit `audit_20261207T053137Z.json`: `verdict=PASS`, `archive_ready=true`, `issues=[]`, mode `four-rank`.
- R2: six-piece archive `r2:genrec/417/` (52 files), ledger updated — see `R2_UPLOAD.log`.

## C6 Comparison (same 24,772 rows)

| reference | hits | Δ hits | gained | lost |
|---|---|---|---|---|
| baseline seed A (#719) | 2,104 | +61 | 395 | 334 |
| baseline seed B | 2,227 | −62 | 359 | 421 |
| baseline seed C | 2,372 | −207 | 320 | 527 |
| mean (#719) | **2,234.33** | **−69.33** | — | — |
| stage1 #729 | 2,282 | −117 | 339 | 456 |
| v9 #772 | 2,266 | −101 | 336 | 437 |
| v14 #803 | 2,191 | **−26** | 358 | 384 |
| v13 #800 | 2,186 | −21 | 333 | 354 |
| v8 #768 | 2,163 | +2 | 341 | 339 |
| v7 #766 | 2,164 | +1 | 359 | 358 |
| base_rq | 2,093 | +72 | 740 | 668 |
| R2 163 (graphcoord) | 2,550 | −385 | 332 | 717 |
| R2 123 (beh) | 2,566 | −401 | 511 | 912 |

First-loss: L1 12,719 · L2 7,637 · L3 1,552 · full-SID 699. Conditional `L2|L1 = 0.36638`,
`L3|L2 = 0.64855`. Zero-hit share: L1 0.5134, L2 0.8217, L3 0.8844, full 0.9126.

Reading (negative): the signed local term removed the v14/v9 anti-correlation in kernel space
(#805 diagnosis), but the Stage3 recall moved *down* by 26 hits relative to v14 and 21 relative to
v13 — a new target (Procrustes vs v14 `0.48379`) that did not improve ranking. The L1 first-loss falls
to 12,719 (v14 13,173) while L3 first-loss rises to 1,552 (v14 1,337): the signed far-edge enhancement
shifts errors to the deeper levels. The single frozen run is the verdict; no rerun, no tuning, no
seed change. The #719 gate remains unmet on graphrecip; graphffl is not authorised by this issue.
