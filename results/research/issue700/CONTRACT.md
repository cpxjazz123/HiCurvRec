# Issue #700 contract — frozen graphffl baseline calibration

## Infra mode

`FROZEN`. The issue authorizes only rerunning the frozen Euclidean FFL baseline
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq` three times with its existing
code, inputs and target. No mechanism, framework, admission rule, asset or Skill
is modified.

## Problem under test

`baseline_ref(ffl) = 2,304` comes from one Stage3 run of the frozen baseline
(`Dec-02-2026_21-47-21`). The m3 arm showed a single run can overstate the
same-configuration maximum by 101 hits (#653: 2,468 single vs 2,367 rerun max).
`#683` is 2,321 hits, 13 below `S(ffl) = 2,334`; if the ffl baseline's single run
was similarly high, the 2,334 gate is an artifact of one draw.

## Root cause hypotheses

- H1 (supported by #653 analogue, untested for ffl): same-configuration Stage2+
  Stage3 runs vary because sparse propagation and four-rank reduction are not
  bitwise deterministic; a single baseline draw is not a stable reference.
- H0 (null): the single 2,304 draw is representative; reruns stay within a small
  window and `S(ffl) = 2,334` is a real gate.

## Discrimination

Three independent full-chain runs (same frozen tree, seed 42, 1000 Stage2 epochs,
Stage3 150 epochs, beam 20). Compute min/median/max of hits. If the span is
material (the issue sets >150 as "large"), H1 holds and the single baseline is
not treated as exact. The decision rule is fixed by the issue: new
`baseline_ref = max(three)`, `S = baseline_ref + 30`; no candidate-favouring
selection.

## Falsifiable predictions

- If H1: the three-run range is nontrivial and the new maximum is used.
- If H0: the three-run range is tight around 2,304.
- In both cases `#683`, `#685`, `#665` are re-evaluated against the new S.

## Decision metric

Stage3 `test_R@10` and hit count over the frozen 24,772-row test set. Secondary
evidence: Stage2 SID sha256, three-level collision, `l1_hard_er`, Stage4 verdict,
R2 archive id.

## Acceptance checklist

- C1 preflight: baseline files and FFL target sha256 match R2 entry 205 / frozen constants.
- C2 three Stage2 runs complete with distinct run ids and SID exports.
- C3 per-run SID sha256, collision, `l1_hard_er` recorded before reading Stage3 scores.
- C4 three Stage3 runs complete at 150/150 epochs, beam 20, 24,772 rows.
- C5 per-run hits/R@10, Stage4 verdict/`archive_ready`, R2 number.
- C6 range min/median/max; original #498 = 2,304 disclosed but excluded from range.
- C7 `baseline_ref(ffl)` = three-run maximum; `S(ffl)` = that + 30.
- C8 re-evaluate #683, #685, #665 and state the next autonomous step.
- C9 six-piece R2 archive for each run with ledger entries.
- C10 evidence, commit and issue comment; issue CLOSED only when C1–C9 pass.
