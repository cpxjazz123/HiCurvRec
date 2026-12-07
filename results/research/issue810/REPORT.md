# Issue #810 report — K_geo v16 graphrecip full Stage2/3/4 run (locked `fe6a06c261`)

Generation: `results/stage3_T5Train/TIGER_2018_graphrecip_geokernel_v16_rq/logs/Amazon_2018_Instruments/Dec-07-2026_16-59-08`
Stage2 run: `stage2_b8ff9245354641f2871dd5df26d3ac67` (exit 0, 4-rank, per-rank 1024, global 4096, 1000 epochs)
Result: **2,234 / 24,772 hits, Recall@10 = 0.09018246407233974** — **FAIL** the #719 three-run mean
`2,234.33` by **0.33 hits** (the strict `>` gate), +69 over v15 (#806, 2,165) and −32 below v9 (#772).

## C1 lock

| item | value |
|---|---|
| tree diff vs `fe6a06c261` | 0 files |
| `model/*.py` vs `graphcoord/TIGER_2018_graphrecip_rq` | byte-identical (4/4) |
| frozen target | `results/research/issue808/graphrecip_geokernel_v16_coords.npz`, sha256 `b70ebfa12cdc73354175980a9040c98f4bc36e5ac1a5256b0a09eb8b9bc12577` = sidecar |

## C2 Stage2 (clean MCP dispatch, `launch`)

| item | value |
|---|---|
| run id | `stage2_b8ff9245354641f2871dd5df26d3ac67` |
| protocol | world 4, per-rank 1024, accumulation 1, global 4096, 1000 epochs, seed 42, KMeans `random_state=42`, exit 0 |
| source digest | `46d92fcac84d048e6c412120f3ee7d15f0e521dfb3be66f339c26da35f9a35da` |
| SID | sha256 `13942a94510e48ba65a9867c6e3cd03ecb23222731bce96b0fe511b0d914c6e5` |
| checkpoint | sha256 `339897b4d2c2ae5aaaa8c28b00d950c69fe52d609291ed073939402781bbfcb4` |
| L1 / L2 / L3 collision | 0.9748034670 / 0.3667607337 / **0.0421286031** |
| occupancy | [250, 255, 256]; distinct L2 6,283; distinct trigrams 9,504 |
| `l1_hard_er` | **19.6020651707** (non-null) |
| P / N / C | 0.1126675 / 0.00574774 / 2.3989238 bits |
| L3 refinement gain | 0.8757374765 bits |
| kernel audit | min 0.5940, q50 0.9688, max 1.5692, mean 1.0570, enhanced 0.4642; max abs drift **0.0** |
| canonical record | `results/stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v16_rq/stage2_metrics/13942a94….json` |

## C3 SID gate

`allow=true`: collision `0.0421286031 < 0.40`; quantisation error `0.0781715968` in band
`[0.035, 0.100]`; effective rank `6.6404500 < 8.0`; no warnings (`C3_SID_QUALITY.json`).

## C4 Stage3 (clean MCP 4-rank DDP, in-test trace)

| item | value |
|---|---|
| generation | `Dec-07-2026_16-59-08` |
| protocol | world 4, batch 1024/rank (global 4096), 150/150 epochs, seed 42, beam 20, `NO_EVAL=True`, `SKIP_TEST=False` |
| hits / rows | **2,234 / 24,772** |
| Recall@10 | **0.09018246407233974** |
| Recall@5 | 0.07266268367511707 |
| NDCG@10 | 0.0670064782458488 |
| `rank_mismatches` | **0** |
| sid sha256 | `13942a94…` |
| stage2 checkpoint sha256 | `339897b4…` |
| stage3 checkpoint sha256 | `a433b491a83bdc525fcba9c6463bae0d6b7b4e7ae39e33b443208bfb0fc7b504` |
| archive binding sha256 | `2238a7d6f482029e9b9b5769924cded5c66a4296eeed94ee1b6c1a7e4d46a9fe` |
| merged trace sha256 | `5c2bea035ca7dabe6d66c2902e5d41d480c304947010861be9fd8ca3e7c18126` |
| trace files | `decode_trace.npz`, `decode_trace_manifest.json`, `decode_trace_table.csv` (+`.meta.json`), 4 rank shards + 4 prediction shards |
| independent reduction | `match=true` (hits 2,234); SID-chain cross-check `PASS` |

## C5 Stage4 + R2

- Stage4 audit `audit_20261207T061201Z.json`: `verdict=PASS`, `archive_ready=true`, `issues=[]`, mode `four-rank`.
- R2: six-piece archive `r2:genrec/418/` (52 files), ledger updated — see `R2_UPLOAD.log`.

## C6 Comparison (same 24,772 rows)

| reference | hits | Δ hits | gained | lost |
|---|---|---|---|---|
| baseline seed A (#719) | 2,104 | +130 | 434 | 304 |
| baseline seed B | 2,227 | +7 | 383 | 376 |
| baseline seed C | 2,372 | −138 | 336 | 474 |
| mean (#719) | **2,234.33** | **−0.33** | — | — |
| stage1 #729 | 2,282 | −48 | 330 | 378 |
| v9 #772 | 2,266 | −32 | 309 | 341 |
| v15 #806 | 2,165 | **+69** | 387 | 318 |
| v14 #803 | 2,191 | +43 | 420 | 377 |
| v13 #800 | 2,186 | +48 | 361 | 313 |
| v8 #768 | 2,163 | +71 | 387 | 316 |
| v7 #766 | 2,164 | +70 | 396 | 326 |
| base_rq | 2,093 | +141 | 774 | 633 |
| R2 163 (graphcoord) | 2,550 | −316 | 321 | 637 |
| R2 123 (beh) | 2,566 | −332 | 526 | 858 |

First-loss: L1 12,956 · L2 7,431 · L3 1,427 · full-SID 724. Conditional `L2|L1 = 0.37111` (highest of
the reciprocal family), `L3|L2 = 0.67457`. Zero-hit share: L1 0.5230, L2 0.8230, L3 0.8806, full 0.9098.

Reading: the v16 mechanism delivered the v9-equivalent kernel field (diagnosis Pearson 0.9999,
Procrustes 0.0075) and recovered +69 hits over v15, but the fresh run lands **0.33 hits below** the
#719 three-run mean — a strict FAIL, and 32 hits below v9's own run. The field is no longer the
limiting factor; the remaining gap is Stage2/Stage3 run variance at this target (the same phenomenon
observed between #795/#797). Per §19g the single frozen run is the verdict: no rerun, no tuning, no
seed change.
