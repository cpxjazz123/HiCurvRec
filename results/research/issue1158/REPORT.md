# Issue #1158 report - v60 freeze tracker and G1-G4 admission spec

## Delivered

- v60 family freeze archive (`V60_FREEZE.md`): v60e invalid; v60g valid negative;
  full v51b-v60g ledger pointer; no training.
- Corrected reopen gates (`G1_G4_ADMISSION.md`): G1 L1/L2 double-prefix freeze;
  G2 exposure Jaccard; G3 per-query dump pre-authorization; G4 structural
  trade-off explanation.
- Machine-checkable G1 script (`g1_check.py`). Control: v60g has L1 0 mismatches
  but L2 7,127 mismatches, so it fails G1 as expected.
- v61 hypothesis template (`V61_TEMPLATE.md`) with the six required fields.
- **Complete v61 hypothesis** (`V61_HYPOTHESIS.md`): Curvature-Consistent L3
  curvature-diffusion target (L3 diffusion), with frozen L1/L2 columns and L3-only
  curvature assignment. It is non-tuning, Stage-2-only, and has explicit
  zero-flow and falsification rules.

## Issue state

**Closeable: COMPLETE_READY_FOR_V61_IMPLEMENTATION.** The issue's condition
(“complete G1-G4 hypothesis”) is now satisfied by `V61_HYPOTHESIS.md`. This does
not authorize a training run; v61 implementation is the next segment.

## Boundaries

No Stage2/SID/Stage3/Stage4/R2, no new training directory, no rerank, no tuning.
