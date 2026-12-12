# Issue #1114 verdict - COMPLETED (first-stage implementation)

| acceptance item | evidence | status |
|---|---|---|
| exact Ollivier edge/node curvature | `test_curvtime.py`; known triangle/bridge | PASS |
| original A unchanged | mutation test | PASS |
| P_k row sums 1; A_k symmetric/zero diag/positive | `test_curvtime.py` | PASS |
| zero curvature gate = Phase 1 bitwise | full-target test | PASS |
| target SHA/digest and valid 2052 | `TARGET_SUMMARY.json` | PASS |
| codebooks 256/256/256 | `test_curvtime.py` | PASS |
| model 4/4 unchanged | `MODEL_DIFF.json` | PASS |
| source scan no W⊙K/new-edge/old components | `test_curvtime.py` | PASS |
| full candidate tests | 70 passed | PASS |
| 4-rank DDP smoke | `DDP_OK world=4` | PASS |
| no Stage2/SID/Stage3/Stage4/R2 | `RUN_LOG.md` | PASS |

Close check: first-stage implementation and tests complete; no training is
authorized by this issue.
