# Issue #818 verdict

**PASS (authorized full Stage2/3/4 run; mechanism locked at `c6efe6e8d4`).**

Headline: Stage3 **2,313 / 24,772 hits**, `Recall@10 = 0.09337155`, `NDCG@10 = 0.06865492`.
The issue #25 adoption criterion `test_R@10 > 0.065` passes, and the frozen #719 reciprocal
reference mean `2,234.33` passes by **+78.67** hits. v17's 114-hit loss is recovered and
surpassed (`+193` vs `2,120`).

## C1–C6

| item | requirement | actual | evidence | verdict |
|---|---|---|---|---|
| C1 | tree == `c6efe6e8d4`/`7c4aff4745`, model zero diff, target sha `76d36667…` | tree diff empty, model 4/4 identical, target `76d36667222d…` | `RUN_LOG.md`, `PROVENANCE.json` (issue 815) | PASS |
| C2 | Stage2 4-GPU DDP, world 4, per-rank 1024, accum 1, global 4096, 1000 epochs, seed 42, metrics + kernel drift | run `stage2_2c13c84902024a6c83c6236c55fb1887`, exit 0, 1000/1000, world 4, per-rank 1024, global 4096; SID `fc7b215c…`; L1/L2/L3 `0.975106/0.379863/0.046664`; occupancy `[247,256,256]`; `l1_hard_er=18.528591 `; kernel drift `0.0` | `stage2_metrics.json`, completion receipt | PASS |
| C3 | `sid_quality` gate | `allow=true`, collision `0.046664 < 0.40`, quant `0.078429`, effective rank `6.598623`, warnings `[]` | `C3_SID_QUALITY.log` | PASS |
| C4 | clean 4-card Stage3, 150 epochs, seed 42, beam 20, in-test trace, bindings | `Dec-07-2026_19-47-49`: world 4, per-rank 1024, global 4096, 150/150, `rank_mismatches=0`; checkpoint `91079668d0c64e11941a28a0d578f00c694c652953abc2d15a30860a35eedcf0`; binding `e6bfb9de…`; trace/manifest/table present | Stage3 result dir | PASS |
| C5 | Stage4 PASS + R2 | audit `PASS`, `archive_ready=true`, `issues=[]` (`audit_20261207T085801Z.json`); **`r2:genrec/421/`** (52 files, ledger updated) | `R2_UPLOAD.log` | PASS |
| C6 | 24,772-row comparison, paired deltas, swaps, first-loss, conditionals, independent recompute | 2,313 hits; +78.67 vs #719; replay reduction `match=true`; SID chain `PASS` | `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`, `SID_CHAIN_CHECK.json` | PASS |

## C6 reference comparison (same 24,772 rows)

| reference | hits | Δ vs v18 | gained rows | lost rows | first-loss L1/L2/L3/full | L2\|L1 | L3\|L2 |
|---|---:|---:|---:|---:|---|---:|---:|
| **v18** | **2,313** | — | — | — | 12,530 / 7,732 / 1,436 / 761 | **0.3684** | **0.6816** |
| #719 seed a | 2,104 | +209 | 512 | 303 | 13,279 / 7,412 / 1,090 / 887 | 0.3551 | 0.7329 |
| #719 seed b | 2,227 | +86 | 453 | 367 | 12,826 / 7,488 / 1,427 / 804 | 0.3732 | 0.6799 |
| #719 seed c | 2,372 | −59 | 376 | 435 | 12,984 / 7,675 / 1,059 / 682 | 0.3489 | 0.7425 |
| #729 stage1 | 2,282 | +31 | 390 | 359 | 12,605 / 7,706 / 1,380 / 799 | 0.3666 | 0.6907 |
| v9 #772 | 2,266 | +47 | 372 | 325 | 12,855 / 7,525 / 1,352 / 774 | 0.3685 | 0.6922 |
| v17 #812 | 2,120 | +193 | 476 | 283 | 13,218 / 7,505 / 1,125 / 804 | 0.3504 | 0.7222 |
| v16 #809 | 2,234 | +79 | 378 | 299 | 12,956 / 7,431 / 1,427 / 724 | 0.3711 | 0.6746 |
| v13 #800 | 2,186 | +127 | 430 | 303 | 12,853 / 7,691 / 1,354 / 688 | 0.3547 | 0.6798 |
| v14 #803 | 2,191 | +122 | 462 | 340 | 13,173 / 7,342 / 1,337 / 729 | 0.3670 | 0.6859 |
| v15 #806 | 2,165 | +148 | 451 | 303 | 12,719 / 7,637 / 1,552 / 699 | 0.3664 | 0.6486 |
| base_rq | 2,093 | +220 | 842 | 622 | 13,845 / 7,484 / 718 / 632 | 0.3151 | 0.7915 |
| R2 163 graphcoord | 2,550 | −237 | 351 | 588 | 12,318 / 8,108 / 1,038 / 758 | 0.3490 | 0.7612 |
| R2 123 beh | 2,566 | −253 | 592 | 845 | 12,117 / 8,353 / 995 / 741 | 0.3399 | 0.7687 |

All reference generations reproduce their archived hit counts exactly
(`hits_match_expected=true` for all 15 references), and every paired row set matches the
candidate's `global_row` ordering.

## Stage-2 SID record (§63, written before Stage3 scores)

- SID `fc7b215c95ae4561749daa3cc131404e8a2b22a13bd3204185d17347ba80c98e`;
  L1/L2/L3 collision `0.975106 / 0.379863 / 0.046664`; occupancy `[247,256,256]`;
  L3 refinement gain `0.903141` bits; `l1_hard_er = 18.528591`;
  L1 positive hit `0.112264`, negative probability `0.006059`; conditional enrichment `1.057968` bits;
  kernel `[0.626079, 1.596720]` mean `1.070624`, enhanced `47.79%`, **drift `0.0`**.
- Canonical record `results/stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v18_rq/stage2_metrics/fc7b215c….json`.

## Interpretation

- H7 **RESOLVED**: restoring the constant `0.5·s_global` on the Gaussian-alpha base recovers the
  v17 loss and beats v16/v9 at the same frozen protocol (2,313).
- H8 **SUPPORTED** (single-seed caveat): the v16 blend removal adds +79 over v16 and +47 over v9;
  the #719 baseline spread (2,104–2,372) is wider than the margin to its own mean.
- H9 **UNTESTED**: v18 remains 237/253 below the R2 163/123 graphcoord arms, so the reciprocal-only
  target family, not the weight schedule, is the remaining gap.

## Closing checks (§6.4)

1. Production code implemented? **YES** — frozen `c6efe6e8d4`, no edits during the run.
2. Required tests executed? **YES** — C1 lock; 59-test suite and DDP smoke are the #815 receipts
   bound to the same tree/commit; no code change invalidated them.
3. Required training completed? **YES** — Stage2 1000/1000 + Stage3 150/150 with artifacts.
4. Infra boundary respected? **YES** — `FROZEN`; `INTEGRITY_BEFORE.sha256 == INTEGRITY_AFTER.sha256`.
5. Executable unfinished task remaining? **NO** — C1–C6 all PASS; R2 archived; issue closable.
