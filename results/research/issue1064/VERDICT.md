# Issue #1064 verdict — v27 implementation

## Result

**IMPLEMENTED / NO TRAINING.** v27 keeps the v26 L1 path and Phase 1 target
bitwise, and adds a gated L3 refinement bias to the last-level cost only.
Candidate suite: **86 passed**; `model/*.py` 4/4 unchanged.

## Acceptance

| id | requirement | evidence | status |
|---|---|---|---|
| C1 | v26 L1/Phase 1 target unchanged | target digest test; copied v26 module | PASS |
| C2 | L3 signal positive/bounded, local/long graph defined | gate test + v26 edge weights | PASS |
| C3 | g=0 L3 bitwise base | wrapper equality test | PASS |
| C4 | 5 mutations killed | `MUTATIONS.md`; tests | PASS |
| C5 | candidate tests green; model 4/4 | 86 passed; `TREE_MANIFEST.json` | PASS |
| C6 | no public runtime/assets/target/Stage3 edit | FROZEN; no such files changed | PASS |
| C7 | no Stage2/Stage3/SID/Stage4/R2 | run log | PASS |
| C8 | cites #1063 diagnosis | `DIAGNOSIS.md`; `HYPOTHESES.json` | PASS |

The training hypothesis H5 is **UNTESTED** and needs a separate authorization issue.
