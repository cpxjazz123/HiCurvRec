# Issue #496 verdict — joint triangle + 4-ring motif diffusion (`graphm34`)

Single formal run, seed 42, no retrain of any reference, no ablation (§19g).
Numbers recomputed from this run's own bytes on the same 24,772 test rows.

| identity | value |
|---|---|
| Stage2 run | `stage2_9561295be543408c9e6070b63a612a34` |
| SID | `.../result/item_sids.json`, sha256 `1fd84b63907a9991e4365d05f3230a779d2baa9677075716222d57c41aba475a` |
| checkpoint | `.../result/rqvae_best.pth` (bound in `graphcoord_head.json`) |
| Stage3 | `Dec-02-2026_21-22-27`; same-run trace |
| Stage4 | `stage4_audit.json`: `PASS`, `archive_ready=true`, `issues=[]` |
| R2 | `r2:genrec/203/` (six pieces, ledger key `TIGER_2018_graphm34_rq/1fd84b63907a`) |

## 1. Requirement-by-requirement

| # | issue requirement | actual | evidence | verdict |
|---|---|---|---|---|
| 1 | baseline copy + provenance | changed `graphcoord.py` (declared identity) + `train_rqvae.py`; added `graphm34.py`, smoke + tests | `PROVENANCE.json` | PASS |
| 1 | fused operator + stats + masks | `motif_tri_sq_coords.npz` `c7e5f122…`; valid 9,761 / 161 masked (2,070 triangle-free ∪ 167 square-free); rank 32, seed 42 | `graphm34_stats.json`, `build_target.py` | PASS |
| 1 | topology controls | forest → 0; `K4` → `0.7 S_△`; pure `C4` → `0.3 S_□`; pure `C5` → 0 | `tests/test_graphm34.py` | PASS |
| 1 | gradient path + zero weight + reload + four-rank smoke | `8 passed`; `DDP_OK world=4 loss=1.63077152 coord=0.00829349`; zero-weight baseline equivalence; reload audit | `tests.txt`, `ddp_smoke.txt`, `MODULE_CHECKS.json` | PASS |
| 2 | four ranks, 1024/rank, global 4096, 1000 epochs, seed 42 | occupancy `242/256/256`, max buckets `170/270/95`; ramp `0→0.02` | `training_metrics.jsonl` | PASS |
| 2 | SID + collision + P/N/C + `l1_hard_er` + change vs R2 163 | collision `0.062084`; `l1_positive_hit_rate=0.103423`, `l1_negative_hit_probability=0.006645`, `l1_hard_er=15.5651`; change L1 `0.983471`, L1+L2 `1.0` | `stage2_metrics/1fd84b63…json` | PASS |
| 3 | SID gate | `allow=true` (collision `0.0621`, quant `0.0680`, rank `6.50`, no warnings) | `sid_quality.json` | PASS |
| 4 | 150 epochs, four ranks, beam 20, same-run trace | 150/150; `R@5=0.0754481`, `R@10=0.0938963`; trace + table + predictions from the test phase | `test_final.json` | PASS |
| 5 | Stage4 | `PASS`, `archive_ready=true`, `issues=[]` | `stage4_audit.json` (`audit_20261202T103146Z`) | PASS |
| 6 | single-run report | sections 2–3 | `stage3_analysis.json` | PASS |

## 2. Paired result (same 24,772 rows)

| comparison | hits | Δ hits | Δ pp | candidate-only / reference-only |
|---|---:|---:|---:|---:|
| candidate | 2,326 | — | — | — |
| vs `base_rq` (`0.08449055385112224`) | 2,093 | **+233** | **+0.9406** | 836 / 603 |
| vs `graphm3` (`0.09962861295010496`) | 2,468 | **−142** | **−0.5732** | 359 / 501 |
| vs `graphm4` (`0.09308897141934443`) | 2,306 | **+20** | **+0.0807** | 462 / 442 |
| vs R2 163 (`0.10293880187308252`) | 2,550 | **−224** | **−0.9042** | 351 / 575 |
| vs R2 123 (`0.1035846923946391`) | 2,566 | **−240** | **−0.9688** | 590 / 830 |

First-failure decomposition / conditional survival:

| level | candidate | graphm3 | graphm4 | R2 163 |
|---|---:|---:|---:|---:|
| L1 first failures | **11,313** | 12,271 | 11,932 | 12,318 |
| L2 first failures | **8,846** | 8,104 | 8,461 | 8,108 |
| L3 first failures | 1,444 | 1,161 | 1,288 | 1,038 |
| full-SID first failures | 843 | 768 | 785 | 758 |
| conditional `L2\|L1` | 0.342745 | 0.351732 | 0.341044 | 0.348964 |
| conditional `L3\|L2` | 0.686972 | 0.735956 | 0.705869 | 0.761160 |
| zero-hit L1/L2/L3/full | 0.456685 / 0.813782 / 0.872073 / 0.906104 | 0.495358 / 0.822501 / 0.869369 / 0.900371 | 0.481673 / 0.823228 / 0.875222 / 0.906911 | 0.497255 / 0.824560 / 0.866462 / 0.897061 |
| L1 mean rank / median / `<20` | 36.442 / 15 / 0.54497 | 39.316 / 19 / 0.50610 | 39.001 / 18 / 0.51986 | — |
| `er` | 15.5651 | 13.4357 | 13.9620 | — |

## 3. Mechanism intermediates

| quantity | value |
|---|---:|
| target coverage | 0.983773 (9,761/9,922) |
| `audit_loss` over 9,892 train items | 0.049746 |
| `audit_swap_delta` | 4.9982e-05 |
| occupancy L1/L2/L3, max buckets | 242/256/256, 170/270/95 |
| L3 collision / refinement gain | 0.062084 / 0.974911 |

## 4. Verdict on the hypotheses

- **H27 REFUTED**: the fusion does **not** beat both singles. It is 142 hits below
  the triangle motif and only 20 above the 4-ring motif.
- **H28 SUPPORTED**: the fused operator behaves like the 4-ring term — L1 first
  failures reach the best value of all candidates (11,313) but L2 first failures
  are the worst (8,846), and the net lands next to `graphm4`.
- **H29 REFUTED**: it does not behave like the triangle motif.
- **H30 SUPPORTED**: fusion recovers L1 coverage but loses L2 precision; the
  two motif advantages are not additive.
- The three-way ordering is stable: `graphm3` (0.099629) > `graphm34`
  (0.093896) ≈ `graphm4` (0.093089) > `base_rq` (0.084491); none reaches
  R2 163 (0.102939).

## 5. Reconciliation

`tools/iteration/replay.py` (`replay.log`): 13/13 PASS (SID chain, independent
reduction of R@5/R@10/NDCG, five artefact hashes); `R@10 = 0.09389633457129017`
agrees with `test_final.json`.

## 6. Closing checks

1. Production code implemented: yes (fused operator + 8 mechanism tests).
2. Tests executed: yes (`tests.txt` 8 passed; `ddp_smoke.txt` world=4).
3. Training completed: yes (four-rank 1000-epoch Stage2 + 150-epoch Stage3; Stage4 PASS).
4. Infra boundary: yes (`FROZEN`; binding revalidated at upload).
5. Unfinished work: none.

## 7. Archive

`r2:genrec/203/` six pieces verified (`r2_upload.log`); ledger key
`TIGER_2018_graphm34_rq/1fd84b63907a`.
