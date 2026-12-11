# Issue #1066 verdict — v28 implementation

## Result

**IMPLEMENTED / NO TRAINING.** v28 applies a deterministic post-hoc L3
calibration after the frozen v26 L1/L2 path. Candidate suite: **85 passed**;
`model/*.py` 4/4 unchanged; target digest unchanged.

## Acceptance

| id | requirement | evidence | status |
|---|---|---|---|
| C1 | v26 L1/L2 and Phase 1 target unchanged | calibration tests; target digest | PASS |
| C2 | L3 transform deterministic, bounded, no motif lookup | `calibrate_tokens`; tests | PASS |
| C3 | g=0 full tokens bitwise v26 | `test_g0_is_bitwise` | PASS |
| C4 | 5 mutations killed | `MUTATIONS.md`; tests | PASS |
| C5 | tests green; model 4/4 | 85 passed; `TREE_MANIFEST.json` | PASS |
| C6 | no public runtime/assets/target/Stage3 edit | FROZEN | PASS |
| C7 | no Stage2/Stage3/SID/Stage4/R2 | run log | PASS |
| C8 | cites #1065 diagnosis | `DIAGNOSIS.md`; `HYPOTHESES.json` | PASS |

The training hypothesis H4 is **UNTESTED** and needs a separate authorization issue.
