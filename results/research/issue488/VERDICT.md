# Issue #488 verdict — triangle-motif spectral coordinates (`graphm3`)

Single formal run, seed 42, no retrain of any reference, no ablation (CLAUDE.md §19g).
All numbers are recomputed from this run's own bytes on the same 24,772 test rows.

| identity | value |
|---|---|
| Stage2 run | `stage2_f0f28598ff2844e39eb9852b063419a3` |
| SID | `.../result/item_sids.json`, sha256 `30acf8636ab60810567b96b0b2efa9e66b582fc3ff0e5c69bfc9997c85a804f2` |
| checkpoint | `.../result/rqvae_best.pth` (state dict bound in `graphcoord_head.json`) |
| Stage3 | `Dec-02-2026_19-35-59`; trace `rank_mismatches=0` |
| Stage4 | `stage4_audit.json`: `PASS`, `archive_ready=true`, `issues=[]` |
| R2 | `r2:genrec/197/` (six pieces, ledger key `TIGER_2018_graphm3_rq/30acf8636ab6`) |

## 1. Requirement-by-requirement

| # | issue requirement | actual | evidence | verdict |
|---|---|---|---|---|
| 1 | copy of the frozen baseline, baseline SHA + file hashes + mechanism diff | 17 candidate files; changed `graphcoord.py` (target identity) and `train_rqvae.py`; added `graphm3.py`, `graphm3_reference.py`, `scripts/ddp_smoke.py`, `tests/test_graphm3.py` | `PROVENANCE.json` | PASS |
| 1 | motif target + stats + isolation + masks | `motif_tri_coords.npz` `25cc820c…`; 73,447 motif edges, 204,756 triangles; 7,852 valid / 2,070 masked (9+31+2,030) | `graphm3_stats.json`, `build_target.py` | PASS |
| 1 | same-degree topology control | forests → `A_tri=0`; `K4` → every edge weight 2; pure 4-ring → 0 | `tests/test_graphm3.py` | PASS |
| 1 | gradient path (encoder through `q1+q2+q3`) | encoder grads nonzero; zero-weight path equals the baseline loss | `test_the_coordinate_gradient_reaches_the_encoder_and_the_cumulative_vector`, `test_the_zero_weight_readout_is_the_baseline_path` | PASS |
| 1 | zero-weight equivalence + reload audit + four-rank DDP smoke | `37→41` tests pass; `DDP_OK world=4 loss=1.63077152 coord=0.00829349`; audit reloads exactly | `tests.txt`, `ddp_smoke.txt`, `MODULE_CHECKS.json` | PASS |
| 2 | four ranks, 1024/rank, global 4096, 1000 epochs, seed 42 | completed, wall 51.6 s; occupancy `239/256/256`, max buckets `210/286/110`; sq-free ramp `0→0.02` | `training_metrics.jsonl` | PASS |
| 2 | SID + collision + P/N/C + `l1_hard_er` + change vs R2 163 | collision `0.071256`; `l1_positive_hit_rate=0.091394`, `l1_negative_hit_probability=0.006802`, `l1_hard_er=13.4357`; change L1 `0.985386`, L1+L2 `1.0` | `stage2_metrics/30acf863…json` | PASS |
| 3 | SID gate, no bypass | `allow=true`, collision `0.0713 < 0.40`, quant `0.0590`, rank `4.04` | `sid_quality.json` | PASS |
| 4 | 150 epochs, four ranks, seed 42, beam 20, same-run trace | 150/150; `R@5=0.0792427`, `R@10=0.0996286`; trace + table + predictions written by the test phase | `test_final.json`, trace identity | PASS |
| 5 | Stage4 `PASS/archive_ready/issues=[]` | exactly that | `stage4_audit.json` (`audit_20261202T084605Z.json`) | PASS |
| 6 | single-run report vs base_rq / R2 163 / R2 123 | sections 2–4 | `stage3_analysis.json` | PASS |

## 2. Paired result (same 24,772 rows)

| comparison | hits | Δ hits | Δ pp | candidate-only / reference-only |
|---|---:|---:|---:|---:|
| candidate | 2,468 | — | — | — |
| vs `base_rq` (R2 119, `0.08449055385112224`) | 2,093 | **+375** | **+1.5138** | 941 / 566 |
| vs R2 163 (`graphcoord`, `0.10293880187308252`) | 2,550 | **−82** | **−0.3310** | 437 / 519 |
| vs R2 123 (`beh_rq`, `0.1035846923946391`) | 2,566 | **−98** | **−0.3956** | 642 / 740 |

First-failure decomposition and conditional survival:

| level | candidate | base_rq | R2 163 |
|---|---:|---:|---:|
| L1 first failures | 12,271 | — | 12,318 |
| L2 first failures | 8,104 | — | 8,108 |
| L3 first failures | 1,161 | — | 1,038 |
| full-SID first failures | 768 | — | 758 |
| conditional `L2\|L1` | 0.351732 | — | 0.348964 |
| conditional `L3\|L2` | 0.735956 | — | 0.761160 |
| conditional `full\|L3` | 0.237330 | — | 0.229141 |
| zero-hit share L1/L2/L3/full | 0.495358 / 0.822501 / 0.869369 / 0.900371 | — | 0.497255 / 0.824560 / 0.866462 / 0.897061 |
| L1 mean rank / median / `<20` | 39.316 / 19 / 0.50610 | — | — |
| `er = p_share_pos/p_share_neg` | 13.4357 | — | — |

## 3. Mechanism intermediates

| quantity | candidate |
|---|---:|
| target coverage (`d_tri>0`) | 0.791373 (7,852/9,922) |
| `audit_loss` over 9,892 train items (9,871 valid) | 0.045208 |
| `audit_swap_delta` (one-row +1.0) | 6.3080e-05 |
| L1/L2/L3 occupancy, max buckets | 239/256/256, 210/286/110 |
| L3 collision | 0.071256 |
| L3 refinement gain (bits) | 1.05603 |

## 4. Verdict on the hypothesis

- **H10 SUPPORTED**: the triangle-motif spectral target, through the baseline
  readout, beats the content baseline by **+375 hits (+1.51 pp)** on the same
  rows.
- **H19 REFUTED**: replacing the plain diffusion coordinate by the triangle-only
  motif loses **82 hits (−0.33 pp)** relative to R2 163; the motif filter drops
  21% of the catalogue (2,030 triangle-free nodes) and the L3 conditional
  survival falls from 0.761 to 0.736.
- Occupancy stayed in the baseline band (`239/256/256`), so unlike #485 this
  mechanism did not destabilise allocation; the residual gap is a target-content
  effect, not a routing collapse.

## 5. Reconciliation

`tools/iteration/replay.py` on the generation (`replay.log`): 13/13 PASS —
SID chain (4), independent reduction of `test_recall@5/@10` and `test_ndcg@5/@10`,
and all five artefact hashes.  The prior analysis script and the replay agree on
`R@10 = 0.09962861295010496`; `test_final.json` was produced by the same run, not
a replay.

## 6. Closing checks (skill §6.4)

1. Production code implemented: yes (mechanism in the candidate trainer/model, 41 tests).
2. Required tests executed: yes (`tests.txt` 41 passed; `ddp_smoke.txt` world=4).
3. Training completed: yes (four-rank 1000-epoch Stage2 + 150-epoch Stage3, Stage4 PASS).
4. Infra boundary: yes (`FROZEN`; the archive binding re-validated every source hash at upload).
5. Unfinished work: none.

## 7. Archive

Six pieces uploaded to `r2:genrec/197/` and verified (`r2_upload.log`): mechanism
source + `stage2_source.tar.gz` + `archive_binding.json`, `item_sids.json`,
`rqvae_best.pth`, `recall.json`, `decode_trace.npz`, `decode_trace_table.csv`;
ledger key `TIGER_2018_graphm3_rq/30acf8636ab6`.
