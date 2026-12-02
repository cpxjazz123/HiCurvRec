# Issue #498 verdict — directed FFL motif diffusion (`graphffl`)

Single formal run, seed 42, no retrain of any reference, no ablation (§19g).
Numbers recomputed from this run's own bytes on the same 24,772 test rows.

| identity | value |
|---|---|
| Stage2 run | `stage2_031189f305a349ff888ba68774175880` |
| SID | `.../result/item_sids.json`, sha256 `3bb023558903aaf0a74c67d2e465a1fef7a1585d83ee95e051d68f3fb820e133` |
| checkpoint | `.../result/rqvae_best.pth` (bound in `graphcoord_head.json`) |
| Stage3 | `Dec-02-2026_21-47-21`; same-run trace |
| Stage4 | `stage4_audit.json`: `PASS`, `archive_ready=true`, `issues=[]` |
| R2 | `r2:genrec/205/` (six pieces, ledger key `TIGER_2018_graphffl_rq/3bb023558903`) |

## 1. Requirement-by-requirement

| # | issue requirement | actual | evidence | verdict |
|---|---|---|---|---|
| 1 | baseline copy + provenance | changed `graphcoord.py` (declared identity) + `train_rqvae.py`; added `graphffl.py`, smoke + tests | `PROVENANCE.json` | PASS |
| 1 | FFL operator + stats + masks | `motif_ffl_coords.npz` `35653c73…`; 118,942 directed edges, 68,017 motif undirected edges, 265,123 FFLs; valid 7,432 / 2490 masked | `graphffl_stats.json`, `build_target.py` | PASS |
| 1 | directed topology controls | directed 3-cycle → 0; transitive triangle → unit edges (`ΣW = 3`); forest / non-transitive V → 0 | `tests/test_graphffl.py` | PASS |
| 1 | gradient path + zero weight + reload + four-rank smoke | `7 passed`; `DDP_OK world=4 loss=1.63077152 coord=0.00829349`; zero-weight baseline equivalence; reload audit | `tests.txt`, `ddp_smoke.txt`, `MODULE_CHECKS.json` | PASS |
| 2 | four ranks, 1024/rank, global 4096, 1000 epochs, seed 42 | occupancy `239/256/256`; ramp `0→0.02` | `training_metrics.jsonl` | PASS |
| 2 | SID + collision + P/N/C + `l1_hard_er` + change vs R2 163 | collision `0.070651`; `l1_positive_hit_rate=0.098175`, `l1_negative_hit_probability=0.006636`, `l1_hard_er=14.7953`; change L1 `0.978331`, L1+L2 `0.999798` | `stage2_metrics/3bb02355…json` | PASS |
| 3 | SID gate | `allow=true` (collision `0.0707`, quant `0.0611`, rank `4.41`, no warnings) | `sid_quality.json` | PASS |
| 4 | 150 epochs, four ranks, beam 20, same-run trace | 150/150; `R@5=0.0734700`, `R@10=0.0930082`; trace + table + predictions from the test phase | `test_final.json` | PASS |
| 5 | Stage4 | `PASS`, `archive_ready=true`, `issues=[]` | `stage4_audit.json` (`audit_20261202T105540Z`) | PASS |
| 6 | single-run report | sections 2–3 | `stage3_analysis.json` | PASS |

## 2. Paired result (same 24,772 rows)

| comparison | hits | Δ hits | Δ pp | candidate-only / reference-only |
|---|---:|---:|---:|---:|
| candidate | 2,304 | — | — | — |
| vs `base_rq` (`0.08449055385112224`) | 2,093 | **+211** | **+0.8518** | 831 / 620 |
| vs `graphm3` (`0.09962861295010496`) | 2,468 | **−164** | **−0.6620** | 333 / 497 |
| vs R2 163 (`0.10293880187308252`) | 2,550 | **−246** | **−0.9931** | 387 / 633 |
| vs R2 123 (`0.1035846923946391`) | 2,566 | **−262** | **−1.0576** | 577 / 839 |

First-failure decomposition / conditional survival:

| level | candidate | graphm3 | R2 163 |
|---|---:|---:|---:|
| L1 first failures | 11,923 | 12,271 | 12,318 |
| L2 first failures | 8,455 | 8,104 | 8,108 |
| L3 first failures | 1,206 | 1,161 | 1,038 |
| full-SID first failures | 884 | 768 | 758 |
| conditional `L2\|L1` | 0.341972 | 0.351732 | 0.348964 |
| conditional `L3\|L2` | 0.725535 | 0.735956 | 0.761160 |
| conditional `full\|L3` | 0.277290 | 0.237330 | 0.229141 |
| zero-hit L1/L2/L3/full | 0.481310 / 0.822622 / 0.871306 / 0.906992 | 0.495358 / 0.822501 / 0.869369 / 0.900371 | 0.497255 / 0.824560 / 0.866462 / 0.897061 |
| L1 mean rank / median / `<20` | 37.928 / 18 / 0.52018 | 39.316 / 19 / 0.50610 | — |
| `er` | 14.7953 | 13.4357 | — |

## 3. Mechanism intermediates

| quantity | value |
|---|---:|
| target coverage | 0.749043 (7,432/9,922) |
| `audit_loss` over 9,892 train items | 0.043963 |
| `audit_swap_delta` | 6.6601e-05 |
| occupancy L1/L2/L3 | 239/256/256 |
| L3 collision / refinement gain | 0.070651 / 1.073736 |

## 4. Verdict on the hypotheses

- **H31 REFUTED**: direction-aware FFL closure is **not** a better inductive bias
  than undirected closure: 164 hits below `graphm3` and only +211 over `base_rq`.
- **H32 SUPPORTED**: the FFL filter keeps 7,432/9,922 nodes (74.9%), the smallest
  coverage of every motif target tested, and the L2/L3 stages do not recover the
  loss: L2 first failures 8,455 vs 8,104 and conditional `L3|L2` 0.726 vs 0.736.
- The motif-target ordering is now: `graphm3` (undirected triangle, 0.099629) >
  `graphm34` (0.093896) ≈ `graphm4` (0.093089) ≈ `graphffl` (0.093008) >
  `base_rq` (0.084491); all below R2 163 (0.102939).

## 5. Reconciliation

`tools/iteration/replay.py` (`replay.log`): 13/13 PASS (SID chain, independent
reduction of R@5/R@10/NDCG, five artefact hashes); `R@10 = 0.09300823510414985`
agrees with `test_final.json`.

## 6. Closing checks

1. Production code implemented: yes (directed FFL operator + 7 mechanism tests).
2. Tests executed: yes (`tests.txt` 7 passed; `ddp_smoke.txt` world=4).
3. Training completed: yes (four-rank 1000-epoch Stage2 + 150-epoch Stage3; Stage4 PASS).
4. Infra boundary: yes (`FROZEN`; binding revalidated at upload).
5. Unfinished work: none.

## 7. Archive

`r2:genrec/205/` six pieces verified (`r2_upload.log`); ledger key
`TIGER_2018_graphffl_rq/3bb023558903`.
