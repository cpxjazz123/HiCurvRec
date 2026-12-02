# Issue #489 verdict — dual-motif hierarchical coordinates (`graphhier`)

Single formal run, seed 42, no retrain of any reference, no ablation (§19g).
All numbers recomputed from this run's own bytes on the same 24,772 test rows.

| identity | value |
|---|---|
| Stage2 run | `stage2_e761ca0070414f8bab7f0418b5a53137` |
| SID | `.../result/item_sids.json`, sha256 `08c37610972714dd524efba6344a669de7488aa93737094ce630212181169edc` |
| checkpoint | `.../result/rqvae_best.pth` (state dict bound in both head records) |
| Stage3 | `Dec-02-2026_19-50-12`; same-run trace |
| Stage4 | `stage4_audit.json`: `PASS`, `archive_ready=true`, `issues=[]` |
| R2 | `r2:genrec/198/` (six pieces, ledger key `TIGER_2018_graphhier_rq/08c376109727`) |

## 1. Requirement-by-requirement

| # | issue requirement | actual | evidence | verdict |
|---|---|---|---|---|
| 1 | baseline copy + provenance | changed `graphcoord.py` (declared identity), `model/layers.py`, `model/model.py`, `train_rqvae.py`; added `graphhier.py`, smoke + tests | `PROVENANCE.json` | PASS |
| 1 | dual target + stats + masks | `hier_motif_coords.npz` `391ba9bf…`; triangle 7,852/9,922 valid, de-chorded square 9,755 valid / 167 masked, 398,562 motif pairs | `graphhier_stats.json` | PASS |
| 1 | topology controls | forests → both motifs zero; `K4` → triangle weight 2, square zero; pure 4-ring → square motif nonzero, triangle zero; pure 5-ring → both zero | `tests/test_graphhier.py` | PASS |
| 1 | gradient path (L1 from `q1`, L2 from `q1+q2`) | level vectors match a manual per-level recomputation; both heads reach the encoder | `test_the_level_vectors_agree_with_the_public_cumulative_vector`, `test_both_heads_backpropagate_into_the_encoder` | PASS |
| 1 | zero-weight equivalence + reload audit + four-rank DDP | `40 passed`; `DDP_OK world=4 loss=1.62917697 l1=0.00143892 l2=0.00525994` | `tests.txt`, `ddp_smoke.txt` | PASS |
| 2 | four ranks, 1024/rank, global 4096, 1000 epochs, seed 42 | wall 51.0 s; occupancy `253/256/256`, max buckets `141/218/102`; `hier_weight` ramp reaches 0.01 at epoch 1000 | `training_metrics.jsonl` | PASS |
| 2 | SID + collision + P/N/C + `l1_hard_er` + change vs R2 163 | collision `0.034368`; `l1_positive_hit_rate=0.084854`, `l1_negative_hit_probability=0.005449`, `l1_hard_er=15.5719`; change L1 `0.983471`, L1+L2 `0.999798` | `stage2_metrics/08c37610…json` | PASS |
| 3 | SID gate | `allow=true` (collision `0.0344`, quant `0.0851`, rank `6.52`) | `sid_quality.json` | PASS |
| 4 | 150 epochs, four ranks, beam 20, same-run trace | 150/150; `R@5=0.0773858`, `R@10=0.0962377`; trace + table + predictions from the test phase | `test_final.json` | PASS |
| 5 | Stage4 | `PASS`, `archive_ready=true`, `issues=[]` | `stage4_audit.json` (`audit_20261202T085810Z`) | PASS |
| 6 | single-run report | sections 2–3 | `stage3_analysis.json` | PASS |

## 2. Paired result (same 24,772 rows)

| comparison | hits | Δ hits | Δ pp | candidate-only / reference-only |
|---|---:|---:|---:|---:|
| candidate | 2,384 | — | — | — |
| vs `base_rq` (`0.08449055385112224`) | 2,093 | **+291** | **+1.1747** | 893 / 602 |
| vs R2 163 (`0.10293880187308252`) | 2,550 | **−166** | **−0.6701** | 390 / 556 |
| vs R2 123 (`0.1035846923946391`) | 2,566 | **−182** | **−0.7347** | 606 / 788 |

First-failure decomposition / conditional survival:

| level | candidate | R2 163 |
|---|---:|---:|
| L1 first failures | 11,556 | 12,318 |
| L2 first failures | 8,520 | 8,108 |
| L3 first failures | 1,533 | 1,038 |
| full-SID first failures | 779 | 758 |
| conditional `L2\|L1` | 0.355327 | 0.348964 |
| conditional `L3\|L2` | 0.673552 | 0.761160 |
| conditional `full\|L3` | 0.246285 | 0.229141 |
| zero-hit L1/L2/L3/full | 0.466494 / 0.810431 / 0.872316 / 0.903762 | 0.497255 / 0.824560 / 0.866462 / 0.897061 |
| L1 mean rank / median / `<20` | 37.470 / 16 / 0.53480 | — |
| `er` | 15.5719 | — |

## 3. Mechanism intermediates

| quantity | value |
|---|---:|
| triangle coverage / square coverage | 0.791373 / 0.983169 |
| `audit_loss_l1` / `audit_loss_l2` | 0.039565 / 0.066904 |
| `audit_swap_delta_l1` / `_l2` | 6.5744e-05 / 5.1297e-05 |
| occupancy L1/L2/L3, max buckets | 253/256/256, 141/218/102 |
| L3 collision / refinement gain | 0.034368 / 0.862863 |

Reading: the hierarchy moved L1 first failures down by 762 rows versus R2 163
(11,556 vs 12,318) and kept occupancy in the baseline band, but **L3 first
failures rose by 495** (1,533 vs 1,038) and conditional `L3|L2` fell to 0.674.
The net is +291 hits over `base_rq` and −166 versus R2 163.

## 4. Verdict on the hypotheses

- **H13 SUPPORTED** (as stated): the two-head hierarchical target beats the content
  baseline by +291 hits (+1.17 pp) without moving occupancy (253/256/256).
- **H20 REFUTED**: separating triangle L1 and de-chorded-4-ring L2 does *not* beat
  the plain diffusion coordinate; the L3 stage loses more than the L1 stage gains.
- **H15 (coverage artefact) NOT SUPPORTED as the explanation**: triangle coverage
  0.791 matches #488, yet the L3 loss appears through the L2 target, not through
  missing rows.

## 5. Reconciliation

`tools/iteration/replay.py` (`replay.log`): 13/13 PASS — SID chain, independent
reduction of R@5/R@10/NDCG and all artefact hashes; `R@10 = 0.09623768771193282`
agrees with `test_final.json`.  The two head audits are bound to the same
checkpoint state dict in their JSON records.

## 6. Closing checks

1. Production code implemented: yes (dual-head trainer/model + 40 tests).
2. Tests executed: yes (`tests.txt` 40 passed; `ddp_smoke.txt` world=4).
3. Training completed: yes (four-rank 1000-epoch Stage2 + 150-epoch Stage3; Stage4 PASS).
4. Infra boundary: yes (`FROZEN`; binding revalidated at upload).
5. Unfinished work: none.

## 7. Archive

`r2:genrec/198/` six pieces verified (`r2_upload.log`); ledger key
`TIGER_2018_graphhier_rq/08c376109727`.
