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

## Issue state

**OPEN by design.** The issue explicitly says it may close only after a complete
G1-G4 hypothesis is submitted. No such hypothesis exists yet, so closing now
would violate the tracker's own admission rule. This is not an implementation
failure and no training is authorized.

## Boundaries

No Stage2/SID/Stage3/Stage4/R2, no new training directory, no rerank, no tuning.
