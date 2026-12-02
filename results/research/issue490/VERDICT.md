# Issue #490 verdict — fragmentation-gated coordinate distillation (`graphgate`)

Single formal run, seed 42, no retrain of any reference, no ablation (§19g).
Numbers recomputed from this run's own bytes on the same 24,772 test rows.

| identity | value |
|---|---|
| Stage2 run | `stage2_c631534e9ded4166ad6a4038d3ff023c` |
| SID | `.../result/item_sids.json`, sha256 `087aaa2ed1a5f47fc90f9458e983d818cadd17f52baed029dcb8151ee1f3cc56` |
| checkpoint | `.../result/rqvae_best.pth` (bound in `graphcoord_head.json`) |
| Stage3 | `Dec-02-2026_20-05-25`; same-run trace |
| Stage4 | `stage4_audit.json`: `PASS`, `archive_ready=true`, `issues=[]` |
| R2 | `r2:genrec/199/` (six pieces, ledger key `TIGER_2018_graphgate_rq/087aaa2ed1a5`) |

## 1. Requirement-by-requirement

| # | issue requirement | actual | evidence | verdict |
|---|---|---|---|---|
| 1 | baseline copy + provenance | changed `graphcoord.py` (declared 378 identity) and `train_rqvae.py`; added `graphgate.py`, smoke + tests | `PROVENANCE.json` | PASS |
| 1 | gate definition + stats + non-popularity | `gate_weights.npz` `bac8b8de…`; mean over 9,882 valid nodes `1.0`, range `0.3659–1.6400`, Pearson `0.012797`, Spearman `0.048397` | `graphgate_stats.json`, `build_gate.py` | PASS |
| 1 | same-degree control | 4-ring neighbourhood `f=0` vs two separated edges `f=0.5`; monotone decreasing gate | `test_lower_fragmentation_at_equal_degree_gets_a_higher_weight`, `test_the_gate_is_normalised_clipped_and_monotone` | PASS |
| 1 | `alpha=0` bitwise baseline + gradient path + reload | unit weights reproduce `graph_coordinate_loss`; encoder grads nonzero; reload reproduces the gated audit | `test_unit_weights_reduce_to_the_unweighted_huber`, `test_the_weighted_loss_gradient_reaches_the_encoder`, `test_checkpoint_reload_reproduces_the_gated_audit` | PASS |
| 1 | four-rank DDP smoke + strong-root regression | `37 passed`; `DDP_OK world=4 loss=1.63094532 coord=0.00846728`; target resolved from the strong marker | `tests.log/r2`, `ddp_smoke.txt`, `test_the_coordinate_target_is_resolved_from_the_strong_repo_marker` | PASS |
| 2 | four ranks, 1024/rank, global 4096, 1000 epochs, seed 42 | wall ~51 s; ramp `0→0.02`, gate active from epoch 501 (`graph_loss` 8.35e-06 at 501 → 2.60e-03 at 1000) | `training_metrics.jsonl` | PASS |
| 2 | SID + collision + P/N/C + `l1_hard_er` + change vs R2 163 | collision `0.037089`; `l1_positive_hit_rate=0.107864`, `l1_negative_hit_probability=0.006250`, `l1_hard_er=17.2585`; change L1 `0.980851`, L1+L2 `0.999899` | `stage2_metrics/087aaa2e…json` | PASS |
| 3 | SID gate | `allow=true`; warnings quant `0.1047 > 0.100` and effective rank `8.93 > 8.0` (diagnostics only, §89) | `sid_quality.json` | PASS |
| 4 | 150 epochs, four ranks, beam 20, same-run trace | 150/150; `R@5=0.0775472`, `R@10=0.0976506`; trace + table + predictions from the test phase | `test_final.json` | PASS |
| 5 | Stage4 | `PASS`, `archive_ready=true`, `issues=[]` | `stage4_audit.json` (`audit_20261202T091315Z`) | PASS |
| 6 | single-run report | sections 2–3 | `stage3_analysis.json` | PASS |

## 2. Paired result (same 24,772 rows)

| comparison | hits | Δ hits | Δ pp | candidate-only / reference-only |
|---|---:|---:|---:|---:|
| candidate | 2,419 | — | — | — |
| vs `base_rq` (`0.08449055385112224`) | 2,093 | **+326** | **+1.3160** | 917 / 591 |
| vs R2 163 (`0.10293880187308252`) | 2,550 | **−131** | **−0.5288** | 368 / 499 |
| vs R2 123 (`0.1035846923946391`) | 2,566 | **−147** | **−0.5934** | 644 / 791 |

First-failure decomposition / conditional survival:

| level | candidate | R2 163 |
|---|---:|---:|
| L1 first failures | 12,821 | 12,318 |
| L2 first failures | **7,777** | 8,108 |
| L3 first failures | 1,025 | 1,038 |
| full-SID first failures | **730** | 758 |
| conditional `L2\|L1` | 0.349259 | 0.348964 |
| conditional `L3\|L2` | 0.754432 | 0.761160 |
| conditional `full\|L3` | 0.231820 | 0.229141 |
| zero-hit L1/L2/L3/full | 0.517560 / 0.831503 / 0.872881 / 0.902349 | 0.497255 / 0.824560 / 0.866462 / 0.897061 |
| L1 mean rank / median / `<20` | 43.001 / 21 / 0.48494 | — |
| `er` | 17.2585 | — |

Reading: gating improved **L2 first failures by 331 rows** (7,777 vs 8,108) and
full-SID failures by 28 (730 vs 758), with L3 essentially unchanged (1,025 vs
1,038) — but **L1 first failures rose by 503** (12,821 vs 12,318).  Net −131 hits
versus R2 163, +326 versus the content baseline.

## 3. Mechanism intermediates

| quantity | value |
|---|---:|
| gate mean over valid nodes / range | 1.0 / 0.3659–1.6400 |
| `audit_loss` (gated) / `audit_swap_delta` | 0.130296 / 3.2678e-05 |
| coordinate target coverage | 0.999093 |
| occupancy L1/L2/L3, max buckets | 252/254/256, 261/?/? |
| L3 collision / refinement gain | 0.037089 / 0.903962 |
| SID gate diagnostics | quant `0.1047`, effective rank `8.93` (both out of band) |

## 4. Verdict on the hypotheses

- **H17 SUPPORTED as stated** (beats the content baseline): +326 hits (+1.32 pp).
- **H21 REFUTED**: pure reweighting does *not* beat the frozen GraphCoord run;
  the L2 gain does not compensate the L1 loss.
- **H18 (no effect) REFUTED**: the gate changes the decomposition materially —
  L2 first failures down 331 rows, L1 up 503, i.e. the gate is not inert.
- **H16 REFUTED** (non-popularity): Pearson/Spearman against degree are
  `0.0128 / 0.0484`, both below 0.05.

## 5. Reconciliation

`tools/iteration/replay.py` (`replay.log`): 13/13 PASS (SID chain, independent
reduction of R@5/R@10/NDCG, five artefact hashes); `R@10 = 0.09765057322783788`
agrees with `test_final.json`; the gated audit is bound to the archived
checkpoint state dict.

## 6. Closing checks

1. Production code implemented: yes (gate + weighted loss + 37 tests).
2. Tests executed: yes (`tests.log` 37 passed; `ddp_smoke.txt` world=4).
3. Training completed: yes (four-rank 1000-epoch Stage2 + 150-epoch Stage3; Stage4 PASS).
4. Infra boundary: yes (`FROZEN`; binding revalidated at upload; the two gate
   diagnostics are §89 warnings, not gates).
5. Unfinished work: none.

## 7. Archive

`r2:genrec/199/` six pieces verified (`r2_upload.log`); ledger key
`TIGER_2018_graphgate_rq/087aaa2ed1a5`.
