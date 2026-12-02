# Issue #495 verdict — de-chorded 4-ring motif spectral coordinates (`graphm4`)

Single formal run, seed 42, no retrain of any reference, no ablation (§19g).
All numbers recomputed from this run's own bytes on the same 24,772 test rows.

| identity | value |
|---|---|
| Stage2 run | `stage2_d949cf8561db459182a65a16aeeae25c` |
| SID | `.../result/item_sids.json`, sha256 `ebdab66cd0bff53a888083e353f37f92e63690c1573be5259feb3c10cf14b42d` |
| checkpoint | `.../result/rqvae_best.pth` (bound in `graphcoord_head.json`) |
| Stage3 | `Dec-02-2026_20-55-21`; same-run trace |
| Stage4 | `stage4_audit.json`: `PASS`, `archive_ready=true`, `issues=[]` |
| R2 | `r2:genrec/201/` (six pieces, ledger key `TIGER_2018_graphm4_rq/ebdab66cd0bf`) |

## 1. Requirement-by-requirement

| # | issue requirement | actual | evidence | verdict |
|---|---|---|---|---|
| 1 | baseline copy + provenance | changed `graphcoord.py` (declared identity) + `train_rqvae.py`; added `graphm4.py`, `graphm4_reference.py`, smoke + tests | `PROVENANCE.json` | PASS |
| 1 | motif target + stats + masks | `motif_sq_coords.npz` `adda84ae…`; 9,755 valid / 167 masked (9+31+127); 398,562 undirected pairs; rank 32, seed 42 | `graphm4_stats.json`, `build_target.py` | PASS |
| 1 | topology controls | pure C4 keeps the opposite pairs at weight 2; C5 / forest / `K4` → zero; direct edges never survive; brute-force reference agrees | `tests/test_graphm4.py` | PASS |
| 1 | gradient path + zero weight + reload + four-rank smoke | `38 passed`; `DDP_OK world=4 loss=1.63077152 coord=0.00829349`; zero weight reproduces the baseline loss; reload reproduces the audit | `tests.txt`, `ddp_smoke.txt`, `MODULE_CHECKS.json` | PASS |
| 2 | four ranks, 1024/rank, global 4096, 1000 epochs, seed 42 | wall 49.5 s; occupancy `249/256/256`, max buckets `144/206/112`; ramp `0→0.02` | `training_metrics.jsonl` | PASS |
| 2 | SID + collision + P/N/C + `l1_hard_er` + change vs R2 163 | collision `0.035981`; `l1_positive_hit_rate=0.088285`, `l1_negative_hit_probability=0.006323`, `l1_hard_er=13.9620`; change L1 `0.976819`, L1+L2 `0.999698` | `stage2_metrics/ebdab66c…json` | PASS |
| 3 | SID gate | `allow=true`; warning effective rank `8.06 > 8.0` (diagnostic only, §89) | `sid_quality.json` | PASS |
| 4 | 150 epochs, four ranks, beam 20, same-run trace | 150/150; `R@5=0.0743985`, `R@10=0.0930890`; trace + table + predictions from the test phase | `test_final.json` | PASS |
| 5 | Stage4 | `PASS`, `archive_ready=true`, `issues=[]` | `stage4_audit.json` (`audit_20261202T100437Z`) | PASS |
| 6 | single-run report | sections 2–3 | `stage3_analysis.json` | PASS |

## 2. Paired result (same 24,772 rows)

| comparison | hits | Δ hits | Δ pp | candidate-only / reference-only |
|---|---:|---:|---:|---:|
| candidate | 2,306 | — | — | — |
| vs `base_rq` (`0.08449055385112224`) | 2,093 | **+213** | **+0.8598** | 869 / 656 |
| vs `graphm3` (`0.09962861295010496`, R2 197) | 2,468 | **−162** | **−0.6540** | 452 / 614 |
| vs R2 163 (`0.10293880187308252`) | 2,550 | **−244** | **−0.9850** | 396 / 640 |
| vs R2 123 (`0.1035846923946391`) | 2,566 | **−260** | **−1.0496** | 613 / 873 |

First-failure decomposition / conditional survival:

| level | candidate | graphm3 | R2 163 |
|---|---:|---:|---:|
| L1 first failures | 11,932 | 12,271 | 12,318 |
| L2 first failures | 8,461 | 8,104 | 8,108 |
| L3 first failures | 1,288 | 1,161 | 1,038 |
| full-SID first failures | 785 | 768 | 758 |
| conditional `L2\|L1` | 0.341044 | 0.351732 | 0.348964 |
| conditional `L3\|L2` | 0.705869 | 0.735956 | 0.761160 |
| conditional `full\|L3` | 0.253963 | 0.237330 | 0.229141 |
| zero-hit L1/L2/L3/full | 0.481673 / 0.823228 / 0.875222 / 0.906911 | 0.495358 / 0.822501 / 0.869369 / 0.900371 | 0.497255 / 0.824560 / 0.866462 / 0.897061 |
| L1 mean rank / median / `<20` | 39.001 / 18 / 0.51986 | 39.316 / 19 / 0.50610 | — |
| `er` | 13.9620 | 13.4357 | — |

## 3. Mechanism intermediates

| quantity | value |
|---|---:|
| target coverage (`d_□>0`) | 0.983169 (9,755/9,922) |
| `audit_loss` over 9,892 train items (9,871 valid) | 0.081601 |
| `audit_swap_delta` (one-row +1.0) | 4.8719e-05 |
| occupancy L1/L2/L3, max buckets | 249/256/256, 144/206/112 |
| L3 collision / refinement gain | 0.035981 / 0.841297 |
| SID gate diagnostic | effective rank `8.06` |

## 4. Verdict on the hypotheses

- **H22 REFUTED**: the 4-ring motif has the higher coverage (98.32% vs 79.14%)
  yet is **162 hits worse** than the triangle motif, so coverage is not the
  binding constraint.
- **H23 SUPPORTED**: the 4-ring signal is noisier — L2 first failures rise
  (8,461 vs 8,104), conditional `L3|L2` falls to 0.706 (vs 0.736), and the net is
  −162 versus `graphm3`.
- **H24 SUPPORTED (observational)**: the shortfall against R2 163 shows up at the
  fine levels (L3 first failures 1,288 vs 1,038), not at L1 (11,932 vs 12,318
  is better).
- **H25 NOT REFUTED**: the plain diffusion coordinate still leads every
  single-motif spectral target tested.

## 5. Reconciliation

`tools/iteration/replay.py` (`replay.log`): 13/13 PASS (SID chain, independent
reduction of R@5/R@10/NDCG, five artefact hashes); `R@10 = 0.09308897141934443`
agrees with `test_final.json`.

## 6. Closing checks

1. Production code implemented: yes (mechanism in the candidate, 38 tests).
2. Tests executed: yes (`tests.txt` 38 passed; `ddp_smoke.txt` world=4).
3. Training completed: yes (four-rank 1000-epoch Stage2 + 150-epoch Stage3; Stage4 PASS).
4. Infra boundary: yes (`FROZEN`; binding revalidated at upload; the rank
   diagnostic is a §89 warning).
5. Unfinished work: none.

## 7. Archive

`r2:genrec/201/` six pieces verified (`r2_upload.log`); ledger key
`TIGER_2018_graphm4_rq/ebdab66cd0bf`.
