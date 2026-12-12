# VERDICT - Issue #1122

**COMPLETED WITH NEGATIVE EXPERIMENT**

| item | issue requirement | actual | evidence | verdict |
|---|---|---|---|---|
| C1 source/target lock | tree + 62bbd5d839; target 7a469de9/2bb1a119 | exact | STAGE2_EVIDENCE.json | PASS |
| C2 Stage2 | single card, 1000 epochs, global 4096, seed 42, one complete run | 1000, world_size=1, 1024x4, seed 42 | logs + STAGE2_EVIDENCE | PASS |
| C3 Stage2 metrics | collision/occupancy/metrics/binding | collision 0.055936; L1 253/167, L2 255/295, L3 256/131; layer record/binding | STAGE2_REPORT, STAGE2_EVIDENCE | PASS |
| C4 Stage3 | single GPU, 150 epochs, seed 42, beam 20, COUNT_ONLY | exact; stage3_count_only=true | TEST_FINAL.json | PASS |
| C5 main metric | full > 2136 positive; otherwise negative | full = 1,643 | STAGE3_RESULT.json | **FAIL (negative)** |
| C5 secondary expectation | L1 > 11,604 | L1 = 8,153 | STAGE3_RESULT.json | **FAIL** |
| C6 scope | no Stage4/R2/replay/multi-seed | none | status/logs | PASS |
| C7 delivery | commit/push/close | commits 47c81dae + final; remote sync checked | git refs | PASS |

## Root cause / knowledge

- H4 (`v50 improves full/L1`) is **REFUTED**.
- H3 (zero-mode component means need to be active to protect L1) remains
  **INCONCLUSIVE**: the negative L1 is consistent with the hypothesis, but no
  ablation isolating zero modes was run.
- H1/H2 remain supported at the operator level.
- No tuning, no repeat seed, no Stage4/R2/replay.

## Next hypothesis (not run)

A component-wise heat kernel with an explicit active zero-mode/component-mean
term; this is a new non-parameter mechanism, not a gain/alpha/t sweep. It must
be pre-registered in a new issue before implementation or training.

## Closure

All issue-required execution is complete. The primary criterion is negative;
the issue is closed as a valid negative result, not as a mechanism crash.
