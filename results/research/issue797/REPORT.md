# Issue #797 report — K_geo v13 graphm3 full Stage2/3/4 run (locked `dccc6ffd58`)

Generation: `results/stage3_T5Train/TIGER_2018_graphm3_geokernel_v13_rq/logs/Amazon_2018_Instruments/Dec-07-2026_14-15-35`
Stage2 run: `stage2_0e4e2b77ba4d4d65944b4f253a4ee91f` (exit 0, 4-rank, per-rank 1024, global 4096, 1000 epochs)
Result: **2,344 / 24,772 hits, Recall@10 = 0.09462296140804134** — **PASS** the #653 three-seed mean
`2,301.33` (+42.67) and §25's `> 0.065`.

## C1 lock

| item | value |
|---|---|
| tree diff vs `dccc6ffd58` | 0 files |
| `model/*.py` vs `graphcoord/TIGER_2018_graphm3_rq` | byte-identical (4/4) |
| frozen target | `results/research/issue796/graphm3_geokernel_v13_coords.npz`, sha256 `d9ae32121a5c3a216bda28270c1bbbc49ea0c654538dfc9850db1929f480b861` = sidecar `target_identity.json` |

## C2 Stage2 (clean MCP dispatch, `launch`)

| item | value |
|---|---|
| run id | `stage2_0e4e2b77ba4d4d65944b4f253a4ee91f` |
| protocol | world 4, per-rank 1024, accumulation 1, global 4096, 1000 epochs, seed 42, KMeans `random_state=42`, exit 0 |
| source digest | `e1945a665179d8eca05a6896f0a7abfeee00207072e3ac291d10dc4e700471ac` |
| SID | sha256 `413609db502d48f4268e433192944639bcf6fe376a61a5763f267b67af6474e7` |
| checkpoint | sha256 `32b5e3c5e0bd933b9aaaa6e5b6a6856aee58855db6f20181a087e62e80434d18` |
| L1 / L2 / L3 collision | 0.9759121145 / 0.4377141705 / **0.0793186857** |
| occupancy | [239, 256, 256]; distinct L2 5,579; distinct trigrams 9,135 |
| `l1_hard_er` | **13.1724902222** (non-null) |
| P / N / C | 0.0897384 / 0.00681256 / 1.49955 bits |
| L3 refinement gain | 1.0565533859 bits |
| kernel audit | min 0.6975, q50 0.9909, max 1.1653, mean 0.9812; max abs drift **0.0** |
| canonical record | `results/stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v13_rq/stage2_metrics/413609db….json` |

## C3 SID gate

`allow=true`: collision `0.07931868574884093 < 0.40`; quantisation error `0.0591660730` in band `[0.035, 0.100]`; effective rank `4.0461798 < 8.0`; no warnings (`C3_SID_QUALITY.json`).

## C4 Stage3 (clean MCP 4-rank DDP, in-test trace)

| item | value |
|---|---|
| generation | `Dec-07-2026_14-15-35` |
| protocol | world 4, batch 1024/rank (global 4096), 150/150 epochs, seed 42, beam 20, `NO_EVAL=True`, `SKIP_TEST=False` |
| hits / rows | **2,344 / 24,772** |
| Recall@10 | **0.09462296140804134** |
| Recall@5 | 0.07682060390763766 |
| NDCG@10 | 0.07090287693916843 |
| `rank_mismatches` | **0** |
| sid sha256 | `413609db502d48f4268e433192944639bcf6fe376a61a5763f267b67af6474e7` |
| stage2 checkpoint sha256 | `32b5e3c5e0bd933b9aaaa6e5b6a6856aee58855db6f20181a087e62e80434d18` |
| stage3 checkpoint sha256 | `f0bd6c5a8f38ac7da6ff42e7f6d61a54964e2ba4b8abfb93e76735b1db711a77` |
| archive binding sha256 | `baa1ce71c2f3425e922de94a6b5c1a2de7ad2b4146aa2139eff939e0ddf36cd3` |
| merged trace sha256 | `26a8228a423a041b318e02084857557e4f31f4856eb8f97686063e074dedc8f7` |
| trace files | `decode_trace.npz`, `decode_trace_manifest.json`, `decode_trace_table.csv` (+`.meta.json`), 4 rank shards + 4 prediction shards |
| independent reduction | `match=true` for R@5/R@10/NDCG@5/NDCG@10; SID-chain cross-check `PASS` |

## C5 Stage4 + R2

- Stage4 audit `audit_20261207T032622Z.json`: `verdict=PASS`, `archive_ready=true`, `issues=[]`, mode `four-rank`.
- R2: `r2:genrec/413/` (52 files, six-piece layout), ledger updated — see `R2_UPLOAD.log`.

## C6 Comparison (same 24,772 rows)

| reference | hits | Δ hits | gained | lost |
|---|---|---|---|---|
| baseline seed A (#653) | 2,367 | −23 | 378 | 401 |
| baseline seed B | 2,237 | +107 | 424 | 317 |
| baseline seed C | 2,300 | +44 | 404 | 360 |
| mean (#653) | **2,301.33** | **+42.67** | — | — |
| stage1 #579 | 2,366 | −22 | 354 | 376 |
| v7 #763 | 2,377 | −33 | 385 | 418 |
| v12 #795 | 2,187 | **+157** | 459 | 302 |
| v11 #792 | 2,297 | +47 | 426 | 379 |
| v5 #756 | 2,296 | +48 | 402 | 354 |
| base_rq | 2,093 | +251 | 855 | 604 |
| R2 163 (graphcoord) | 2,550 | −206 | 344 | 550 |
| R2 123 (beh) | 2,566 | −222 | 598 | 820 |

First-loss: L1 12,305 · L2 8,279 · L3 979 · full-SID 865. Conditional `L2|L1 = 0.33593`
(v12: 0.32064, +1.53 pp), `L3|L2 = 0.76624` (v12: 0.71508). Zero-hit share: L1 0.4967, L2 0.8312,
L3 0.8707, full 0.9054.

Reading: v13 clears the frozen gate and beats every same-target predecessor (v12 +157, v11 +47, v5 +48)
by lifting the conditional L2 survival — the diagnosed weakness of v12 — while remaining below v7
(−33) and seed A (−23); the win over v12 is concentrated in rows v12 missed (459 gained vs 302 lost).
