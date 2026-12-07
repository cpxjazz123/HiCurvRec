# Issue #803 report — K_geo v14 graphrecip full Stage2/3/4 run (locked `270694c8e3`)

Generation: `results/stage3_T5Train/TIGER_2018_graphrecip_geokernel_v14_rq/logs/Amazon_2018_Instruments/Dec-07-2026_15-40-09`
Stage2 run: `stage2_e01eeb79ef2743de8b9c62da732108d7` (exit 0, 4-rank, per-rank 1024, global 4096, 1000 epochs)
Result: **2,191 / 24,772 hits, Recall@10 = 0.08844663329565638** — **FAIL** the #719 three-run mean
`2,234.33` (−43.33); +5 over v13 (#800, 2,186) and −75 below v9 (#772, 2,266).

## C1 lock

| item | value |
|---|---|
| tree diff vs `270694c8e3` | 0 files |
| `model/*.py` vs `graphcoord/TIGER_2018_graphrecip_rq` | byte-identical (4/4) |
| frozen target | `results/research/issue802/graphrecip_geokernel_v14_coords.npz`, sha256 `6103266258744e2c48e6dbe353f3844a89a2555a1154afe9bbe52e9bcb2a1eeb` = sidecar |

## C2 Stage2 (clean MCP dispatch, `launch`)

| item | value |
|---|---|
| run id | `stage2_e01eeb79ef2743de8b9c62da732108d7` |
| protocol | world 4, per-rank 1024, accumulation 1, global 4096, 1000 epochs, seed 42, KMeans `random_state=42`, exit 0 |
| source digest | `d4b2ed24c6b5adb1dc78ea0a1bddaaf17fe39c1d394ce401eed4175ea6161105` |
| SID | sha256 `8946d3e612b67d44f0d5bcd67ad3e79826c58018b505f814caebca46a840fa42` |
| checkpoint | sha256 `5ca66c1716a5f9fdf664018e3d103add26c7829acb1502de04d1d5a71da991c5` |
| L1 / L2 / L3 collision | 0.9754081838 / 0.3493247329 / **0.0411207418** |
| occupancy | [244, 255, 256]; distinct L2 6,456; distinct trigrams 9,514 |
| `l1_hard_er` | **19.3773589056** (non-null) |
| P / N / C | 0.1107702 / 0.00571648 / 1.3412935 bits |
| L3 refinement gain | 0.8109900028 bits |
| kernel audit | min 0.6391, q50 0.9875, max 1.3081, mean 0.9652, enhanced 0.4902; max abs drift **0.0** |
| canonical record | `results/stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v14_rq/stage2_metrics/8946d3e6….json` |

## C3 SID gate

`allow=true`: collision `0.0411207418 < 0.40`; quantisation error `0.0649662352` in band
`[0.035, 0.100]`; effective rank `4.4121868 < 8.0`; no warnings (`C3_SID_QUALITY.json`).

## C4 Stage3 (clean MCP 4-rank DDP, in-test trace)

| item | value |
|---|---|
| generation | `Dec-07-2026_15-40-09` |
| protocol | world 4, batch 1024/rank (global 4096), 150/150 epochs, seed 42, beam 20, `NO_EVAL=True`, `SKIP_TEST=False` |
| hits / rows | **2,191 / 24,772** |
| Recall@10 | **0.08844663329565638** |
| Recall@5 | 0.07217826578394962 |
| NDCG@10 | 0.06551360606123574 |
| `rank_mismatches` | **0** |
| sid sha256 | `8946d3e6…` |
| stage2 checkpoint sha256 | `5ca66c17…` |
| stage3 checkpoint sha256 | `fec98ffcbf6b3820bf1822c9cc4d8276ddb425e0d902910f79eaf20689da4707` |
| archive binding sha256 | `bf58b292c0f9143684b44ef2ffad90defedb9a115348b391b8ee343be57c890b` |
| merged trace sha256 | `7d243049bcef61f31114b3ee2953310228a95bca82cfa42fe96313d424063752` |
| trace files | `decode_trace.npz`, `decode_trace_manifest.json`, `decode_trace_table.csv` (+`.meta.json`), 4 rank shards + 4 prediction shards |
| independent reduction | `match=true` (hits 2,191); SID-chain cross-check `PASS` |

## C5 Stage4 + R2

- Stage4 audit `audit_20261207T044918Z.json`: `verdict=PASS`, `archive_ready=true`, `issues=[]`, mode `four-rank`.
- R2: six-piece archive `r2:genrec/416/` (52 files), ledger updated — see `R2_UPLOAD.log`.

## C6 Comparison (same 24,772 rows)

| reference | hits | Δ hits | gained | lost |
|---|---|---|---|---|
| baseline seed A (#719) | 2,104 | +87 | 448 | 361 |
| baseline seed B | 2,227 | −36 | 391 | 427 |
| baseline seed C | 2,372 | −181 | 326 | 507 |
| mean (#719) | **2,234.33** | **−43.33** | — | — |
| stage1 #729 | 2,282 | −91 | 366 | 457 |
| v9 #772 | 2,266 | −75 | 361 | 436 |
| v13 #800 | 2,186 | +5 | 371 | 366 |
| v8 #768 | 2,163 | +28 | 401 | 373 |
| v7 #766 | 2,164 | +27 | 394 | 367 |
| base_rq | 2,093 | +98 | 780 | 682 |
| R2 163 (graphcoord) | 2,550 | −359 | 355 | 714 |
| R2 123 (beh) | 2,566 | −375 | 529 | 904 |

First-loss: L1 13,173 · L2 7,342 · L3 1,337 · full-SID 729. Conditional `L2|L1 = 0.36701` (v13:
0.35473), `L3|L2 = 0.68593` (v13: 0.67975). Zero-hit share: L1 0.5318, L2 0.8282, L3 0.8821, full 0.9116.

Reading: the repaired kernel field (enhanced 49.02%, median 0.9875) did **not** recover the gate —
2,191 is +5 over v13 (gained 371 / lost 366), i.e. the field repair moved the target but not the
recall level, which is dominated by the reciprocal graph's L1 limitation (first-loss L1 rose to
13,173). The single frozen run is the verdict; no rerun, no tuning, no seed change.
