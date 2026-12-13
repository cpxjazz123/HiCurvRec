## Issue #1158 documentation update

- Corrected #1157's two non-offline reopening clauses in `GATE_CORRECTION.md`.
  Replaced them with G1 (dual-column freeze 0/9,922), G2 (Jaccard exposure),
  G3 (per-query dump pre-authorization; COUNT_ONLY underpowered), G4 (explicit
  `L3|L2` up vs `L1` down causal explanation).
- Archived the v60 family/current curvature-prefix-residual route freeze.
- Created `HYPOTHESIS_TEMPLATE.md` with all G1-G4 slots.
- Source hashes of #1156/#1157 evidence are recorded (6 files).
- No Stage2/SID/Stage3/Stage4/R2, training, evaluation, rerank, or tuning.

This tracker remains **OPEN** per its explicit rule: it can close only after a
complete G1-G4 non-tuning Stage-2 hypothesis is submitted, which is still absent.
