# Issue #812 report — K_geo v17 graphrecip full Stage2/3/4 run (locked `5139c87844`)

Generation: `results/stage3_T5Train/TIGER_2018_graphrecip_geokernel_v17_rq/logs/Amazon_2018_Instruments/Dec-07-2026_18-40-38`
Stage2 run: `stage2_1892a0282a0542f4ac3dd76bfb46a957` (exit 0, 4-rank, per-rank 1024, global 4096, 1000 epochs)
Result: **2,120 / 24,772 hits, Recall@10 = 0.08558049410624899** — **FAIL** the #719 three-run mean
`2,234.33` by **114.33 hits**; −114 vs v16 (#809, 2,234), −146 vs v9 (#772), −162 vs #729 (#729).

## C1 lock

| item | value |
|---|---|
| tree diff vs `5139c87844` | 0 files (`C1_LOCK.json`) |
| `model/*.py` vs `graphcoord/TIGER_2018_graphrecip_rq` | byte-identical (4/4) |
| frozen target | `results/research/issue810/graphrecip_geokernel_v17_coords.npz`, sha256 `87ebc61b76fffb5551e061a99a26367803ef1448c36caca4aa5022c9f3458af8` = sidecar |

## C2 Stage2 (clean MCP dispatch, `launch`)

| item | value |
|---|---|
| run id | `stage2_1892a0282a0542f4ac3dd76bfb46a957` |
| protocol | world 4, per-rank 1024, accumulation 1, global 4096, 1000 epochs, seed 42, KMeans `random_state=42`, exit 0 |
| source digest | `8f8f6795519caccb4c204d41b737816107d8ae595ec5790161c4555a12188083` |
| SID | sha256 `c6435fdfce8d5798a49b497749fc6a034b45602a33f1160c9bc1b1c88360aa99` |
| checkpoint | sha256 `573a75c9b3b83ab9756d945834bd3e2ecf420900440ed5beab60a70d7296cb85` |
| L1 / L2 / L3 collision | 0.9753073977 / 0.3633340052 / **0.0457569039** |
| occupancy | [245, 256, 256]; distinct L2 6,309; distinct trigrams 9,468 |
| `l1_hard_er` | **18.4591625452** (non-null) |
| P / N / C | 0.1054013 / 0.00570997 / 0.9941038 bits |
| L3 refinement gain | 0.8451361001 bits |
| kernel audit | min 0.626378, q50 0.992519, max 1.597217, mean 1.106895, enhanced 0.494410; max abs drift **0.0** |
| canonical record | `results/stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v17_rq/stage2_metrics/c6435fdf….json` |

## C3 SID gate

`allow=true`: collision `0.0457569039 < 0.40`; quantisation error `0.0660881392` in band
`[0.035, 0.100]`; effective rank `4.7763759 < 8.0`; no warnings (`C3_SID_QUALITY.json`).

## C4 Stage3 (clean MCP 4-rank DDP, in-test trace)

| item | value |
|---|---|
| generation | `Dec-07-2026_18-40-38` |
| protocol | world 4, batch 1024/rank (global 4096), 150/150 epochs, seed 42, beam 20, `NO_EVAL=True`, `SKIP_TEST=False` |
| hits / rows | **2,120 / 24,772** |
| Recall@10 | **0.08558049410624899** |
| Recall@5 | 0.06882770870337478 |
| NDCG@10 | 0.06360042895290634 |
| `rank_mismatches` | **0** |
| sid sha256 | `c6435fdf…` |
| stage2 checkpoint sha256 | `573a75c9…` |
| stage3 checkpoint sha256 | `2891bca2c4134522fdf26cd9c876a9720e1df0b7ca7479029134ca30a597e486` |
| archive binding sha256 | `7e4daefebe0037739feeb274ca04781fa0f6445620974480e1143aa18f234d5a` |
| merged trace sha256 | `db93967247201f1e9dcd52ed04f3bc2c0e4fa416ed612359c823c9eae5b440ad` |
| trace files | `decode_trace.npz`, `decode_trace_manifest.json`, `decode_trace_table.csv` (+`.meta.json`), 4 rank shards + 4 prediction shards |
| independent reduction | `match=true` (hits 2,120); SID-chain cross-check `PASS` |

## C5 Stage4 + R2

- Stage4 audit `audit_20261207T075054Z.json`: `verdict=PASS`, `archive_ready=true`, `issues=[]`, mode `four-rank`.
- R2: six-piece archive `r2:genrec/420/` (52 files), ledger updated — see `R2_UPLOAD.log`.

## C6 Comparison (same 24,772 rows)

| reference | hits | Δ hits | gained | lost |
|---|---|---|---|---|
| baseline seed A (#719) | 2,104 | +16 | 372 | 356 |
| baseline seed B | 2,227 | −107 | 348 | 455 |
| baseline seed C | 2,372 | −252 | 301 | 553 |
| mean (#719) | **2,234.33** | **−114.33** | — | — |
| stage1 #729 | 2,282 | −162 | 309 | 471 |
| v9 #772 | 2,266 | −146 | 298 | 444 |
| v16 #809 | 2,234 | **−114** | 303 | 417 |
| v15 #806 | 2,165 | −45 | 317 | 362 |
| v14 #803 | 2,191 | −71 | 343 | 414 |
| v13 #800 | 2,186 | −66 | 303 | 369 |
| v8 #768 | 2,163 | −43 | 327 | 370 |
| v7 #766 | 2,164 | −44 | 335 | 379 |
| base_rq | 2,093 | +27 | 716 | 689 |
| R2 163 (graphcoord) | 2,550 | −430 | 309 | 739 |
| R2 123 (beh) | 2,566 | −446 | 484 | 930 |

First-loss: L1 13,218 · L2 7,505 · L3 1,125 · full-SID 804. Conditional `L2|L1 = 0.350441`,
`L3|L2 = 0.722154`. Zero-hit share: L1 0.5336, L2 0.8365, L3 0.8820, full 0.9144.

## Reading

v17 delivered the intended kernel change (`alpha 7.65e-8`, `norm_weight 7.29e-9`, kernel field
`[0.6264, 1.5972]`, enhanced 49.44%) and passed every artifact gate, but the frozen single run lands
**114 hits below v16** and 146 below v9. The SID diagnostics moved the wrong way for recall:
conditional enrichment fell from v16 `2.3989` to `0.9941` bits and L3 collision rose from
`0.042129` to `0.045757`, while `l1_hard_er` improved (`19.6021 → 18.4592`). The target shift toward
#729 therefore did not improve the end-to-end ranking; it degraded the prefix code structure enough
to lose 114 hits. This is an experiment result, not an implementation failure: no rerun, no tuning,
no second seed. H4 is refuted; H3 (v16 gap as variance) is insufficient to explain this mechanism-level
drop.
