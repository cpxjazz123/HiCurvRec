# Issue #828 verdict

**PASS.** The authorized full Stage2/3/4 run of the locked graphm4 v20 candidate completed
cleanly: **2,372 / 24,772 hits**, `R@10 = 0.09575327`, `NDCG@10 = 0.07229425`. The #495
baseline gate `2,306` passes by **+66**, and v20(m4) exceeds `2,306`, so **v20 now has all
five motifs implemented and run**.

## C1–C6

| item | requirement | actual | evidence | verdict |
|---|---|---|---|---|
| C1 | tree `94caa70ce9`/`d63db08036`, model zero diff, target `7fbf2a33…` | tree diff empty; model 4/4 identical; target `7fbf2a33…` | `RUN_LOG.md` | PASS |
| C2 | Stage2 4-GPU DDP, world 4, per-rank 1024, global 4096, 1000 epochs, seed 42, metrics + kernel drift | `stage2_0ea980d6231c447cbe76278d82c7367e`, exit 0, 1000/1000; SID `4982fe4a…`; L1/L2/L3 `0.974602/0.343882/0.036384`; occupancy `[252,256,256]`; `l1_hard_er=13.051929`; kernel drift `0.0`; 786,506 motif edges | `stage2_metrics.json`, receipt | PASS |
| C3 | `sid_quality` gate | `allow=true`, collision `0.036384 < 0.40`, quant `0.089173` (in band), effective rank `8.123` (warning, diagnostic) | `C3_SID_QUALITY.log` | PASS |
| C4 | clean 4-card Stage3, 150 epochs, seed 42, beam 20, in-test trace, bindings | `Dec-07-2026_22-24-51`, world 4, per-rank 1024, global 4096, 150/150, `rank_mismatches=0`; checkpoint `a40d50a1…`; binding `d8c4fa68…`; trace/manifest/table present | `C4_EVIDENCE.json` | PASS |
| C5 | Stage4 PASS + R2 | `PASS`, `archive_ready=true`, `issues=[]` (`audit_20261207T113332Z.json`); R2 `r2:genrec/425/` (53 files, ledger updated) | `R2_UPLOAD.log` | PASS |
| C6 | 24,772-row metrics, paired deltas/swaps, first-loss, conditionals, independent recompute, five-motif compatibility | see below; replay `match=true`, SID chain `PASS`; compatibility `True` | `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`, `SID_CHAIN_CHECK.json` | PASS |

## C6 comparison (same 24,772 rows)

| reference | hits | Δ vs v20 | gained | lost | first-loss L1/L2/L3/full | L2\|L1 | L3\|L2 |
|---|---:|---:|---:|---:|---|---:|---:|
| **v20 m4** | **2,372** | — | — | — | 12,419 / 7,964 / 1,308 / 709 | 0.3553 | 0.7020 |
| #495 baseline | 2,306 | **+66** | 454 | 388 | — | — | — |
| #663 stage1 | 2,404 | −32 | 382 | 414 | — | — | — |
| v5 #754 | 2,368 | +4 | 431 | 427 | — | — | — |
| v11 #788 | 2,340 | +32 | 445 | 413 | — | — | — |
| #553 curvdiff | 2,313 | +59 | 462 | 403 | — | — | — |
| base_rq | 2,093 | +279 | 896 | 617 | — | — | — |
| R2 163 graphcoord | 2,550 | −178 | 406 | 584 | — | — | — |
| R2 123 beh | 2,566 | −194 | 634 | 828 | — | — | — |

All eight reference generations reproduce their archived hit counts exactly
(`hits_match_expected=true`) and their row sets align with the candidate.

## Five-motif summary (v20 compatibility)

| motif | mechanism | hits | baseline |
|---|---|---:|---:|
| graphwedge | v11 | 2,569 | 2,451 |
| graphm4 | **v20** | **2,372** | 2,306 |
| graphm3 | v13 | 2,344 | 2,301 |
| graphrecip | v18 | 2,313 | 2,234 |
| graphffl | v18 | 2,306 | 2,279 |

`v20(m4) > 2,306` ⇒ **five-motif compatibility achieved**: all five motifs now have a
mechanism implemented, run and above their frozen baselines.

## Interpretation

- The v20 re-centring of the m4 kernel (K `[0.890, 1.111]`, mean `0.998`) recovered the
  v11 gap (+32) and is essentially tied with v5 (+4); it remains 32 below #663 (2,404) and
  far below the R2 arms. This is a positive but modest result for the score transition.
- Mechanism signature: L1 first-loss `12,419` (lowest among the m4 mechanisms),
  L2|L1 `0.3553`, L3|L2 `0.7020`; SID collision `0.036384`, enrichment `2.9605` bits.
- No tuning, no multi-seed, no ablation; the locked mechanism was run once.

## Closing checks (§6.4)

1. Production code implemented? **YES** — frozen `94caa70ce9`, no edits during the run.
2. Required tests executed? **YES** — #827 receipts bound to the same tree/commit (57 tests,
   4-rank DDP smoke); no code change invalidated them.
3. Required training completed? **YES** — Stage2 1000/1000 + Stage3 150/150 with artifacts.
4. Infra boundary respected? **YES** — `FROZEN`; `INTEGRITY_BEFORE == INTEGRITY_AFTER`.
5. Executable unfinished task remaining? **NO** — C1–C6 PASS; R2 archived; issue closable.

## Knowledge increment

H17 stays **RESOLVED**; H18 **RESOLVED**: the single authorized v20(m4) run yields 2,372,
above the #495 baseline (2,306) and essentially tied with v5 (2,368, +4), while below
#663 (2,404). The v20 score transition is a positive, modest improvement for graphm4 and
completes five-motif compatibility.
