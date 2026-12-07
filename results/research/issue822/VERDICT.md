# Issue #822 verdict

**PASS on the frozen gate; neutral/slightly-negative versus the graphffl prior mechanisms.**
The authorized run completed end to end with the locked mechanism; all C1–C6 checks pass.

Headline: **2,306 / 24,772 hits**, `R@10 = 0.09308897`, `NDCG@10 = 0.06982605`.
The frozen #700 three-run mean gate `2,279.00` passes by **+27**; the issue #25 recall
criterion `test_R@10 > 0.065` passes. The result is statistically indistinguishable
from the #700 baseline population (its own three runs span `2,206–2,324`) and **131 hits
below the #774 v9 mechanism (2,437)**.

## C1–C6

| item | requirement | actual | evidence | verdict |
|---|---|---|---|---|
| C1 | tree `5c49b1aa7d`/`c0a6a67a7a`, model zero diff, target SHA `218fe7c1…` | tree diff empty; model 4/4 identical; target `218fe7c174a8…` | `RUN_LOG.md` | PASS |
| C2 | Stage2 4-GPU DDP, world 4, per-rank 1024, global 4096, 1000 epochs, seed 42, metrics + kernel drift | `stage2_c4e58baa48ca4667ad2296d2e07b5380`, exit 0, 1000/1000; SID `be314234…`; L1/L2/L3 `0.974602/0.269099/0.023181`; occupancy `[252,256,256]`; `l1_hard_er=14.006158`; kernel drift `0.0`; directed edges 71,310 | `stage2_metrics.json`, receipt | PASS |
| C3 | `sid_quality` gate | `allow=true`, collision `0.023181 < 0.40`, quant error `0.110971` (warning only), effective rank `7.784307` | `C3_SID_QUALITY.log` | PASS |
| C4 | clean 4-card Stage3, 150 epochs, seed 42, beam 20, in-test trace, bindings | `Dec-07-2026_20-40-09`, world 4, per-rank 1024, global 4096, 150/150, `rank_mismatches=0`; checkpoint `fe765977…`; binding `0d5d6bb6…`; trace/manifest/table present | `C4_EVIDENCE.json` | PASS |
| C5 | Stage4 PASS + R2 | `PASS`, `archive_ready=true`, `issues=[]` (`audit_20261207T094906Z.json`); R2 `r2:genrec/422/` (51 files, ledger updated) | `R2_UPLOAD.log` | PASS |
| C6 | 24,772-row metrics, paired deltas/swaps, first-loss, conditionals, independent recompute, five-motif summary | see below; replay `match=true`, SID chain `PASS` | `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`, `SID_CHAIN_CHECK.json` | PASS |

## C6 comparison (same 24,772 rows)

| reference | hits | Δ vs v18 | gained | lost | first-loss L1/L2/L3/full | L2\|L1 | L3\|L2 |
|---|---:|---:|---:|---:|---|---:|---:|
| **v18 ffl** | **2,306** | — | — | — | 13,457 / 7,799 / 559 / 651 | **0.3107** | 0.8410 |
| #700 R1 | 2,307 | −1 | 415 | 416 | 11,937 / 8,528 / 1,099 / 901 | 0.3356 | 0.7448 |
| #700 R2 | 2,206 | +100 | 463 | 363 | 12,023 / 8,558 / 1,191 / 794 | 0.3287 | 0.7158 |
| #700 R3 | 2,324 | −18 | 390 | 408 | 12,225 / 8,188 / 1,196 / 839 | 0.3474 | 0.7256 |
| #683 stage1 | 2,321 | −15 | 448 | 463 | 12,188 / 8,214 / 1,171 / 878 | 0.3473 | 0.7320 |
| #774 v9 | 2,437 | −131 | 334 | 465 | 13,686 / 7,503 / 497 / 649 | 0.3232 | 0.8613 |
| base_rq | 2,093 | +213 | 834 | 621 | 13,845 / 7,484 / 718 / 632 | 0.3151 | 0.7915 |
| R2 163 graphcoord | 2,550 | −244 | 352 | 596 | 12,318 / 8,108 / 1,038 / 758 | 0.3490 | 0.7612 |
| R2 123 beh | 2,566 | −260 | 560 | 820 | 12,117 / 8,353 / 995 / 741 | 0.3399 | 0.7687 |

All nine reference generations reproduce their archived hit counts exactly
(`hits_match_expected=true`) and their row sets align with the candidate's `global_row`.

NDCG@10: candidate `0.069826` vs #700 R1 `0.069950`, R2 `0.066596`, R3 `0.070515`,
#774 `0.073420` — again inside the baseline span, below v9.

## Stage-2 SID record (§63, written before Stage3 scores)

SID `be314234…`; L1/L2/L3 collision `0.974602 / 0.269099 / 0.023181`; occupancy `[252,256,256]`;
L3 refinement gain `0.601219` bits; `l1_hard_er = 14.006158`; L1 positive hit `0.074035`,
negative probability `0.005286`; conditional enrichment `1.844212` bits; kernel
`[0.687285, 1.178928]` mean `0.986989`, enhanced `50%`, drift `0.0`.

## Interpretation

- **Gate**: PASS (+27 over the #700 mean), but the margin is inside the baseline's own
  118-hit span; the paired outcomes are `−1/+100/−18` against the three #700 runs.
  This is a neutral reproduction of the graphffl baseline, not an improvement.
- **H11 REFUTED**: the v18 balanced map preserves edge ordering (Spearman 0.9973) but the
  target moved by Procrustes 0.0583 and the Stage3 result is 131 hits below v9 #774, not
  "near or above" it.
- **Five-motif summary**: wedge 2,569, m4 2,340, m3 2,344, recip 2,313, ffl 2,306.
  The graphffl arm is the only motif where v18 does not exceed its prior best (#774 2,437).
- **Mechanism signature**: L3 first-loss is very low (559, close to v9's 497 and far below
  the #700 runs' 1,099–1,196) and `L3|L2 = 0.8410`, i.e. the SID chain is strong; the weak
  point is `L2|L1 = 0.3107` (lowest of all listed arms), and the low-end kernel widening
  (`min 0.687` vs v9 `0.820`) did not convert into recall.

## Closing checks (§6.4)

1. Production code implemented? **YES** — frozen `5c49b1aa7d`, no edits during the run.
2. Required tests executed? **YES** — #820 receipts bound to the same tree/commit (61 tests,
   4-rank DDP smoke); no code change invalidated them.
3. Required training completed? **YES** — Stage2 1000/1000 + Stage3 150/150 with artifacts.
4. Infra boundary respected? **YES** — `FROZEN`; `INTEGRITY_BEFORE.sha256 == INTEGRITY_AFTER.sha256`.
5. Executable unfinished task remaining? **NO** — C1–C6 all PASS; R2 archived; issue closable.
