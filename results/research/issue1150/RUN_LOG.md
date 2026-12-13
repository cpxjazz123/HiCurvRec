# Issue #1150 run log

- 2026-12-13: INFRA_MODE = FROZEN; no training/Stage3 rerank/tuning.
- Corrected readout polarity to non-absorbable `||Delta-W*r||/||Delta||`;
  gate `>=0.10`; stored first-minibatch (4096) and 1024-valid-item estimates.
- Computed P0 in float64: zero_mode_max_abs 9.18e-19.
- Recorded checkpoint relation: d4b70223 (e470 Phase-1, SID 221404d6) vs
  47f0ab77 (5d6f prefix checkpoint).
- Re-ran all 12 tests: 12 passed; recomputed all module hashes.
- No Stage2/SID/Stage3/Stage4/R2/replay/training; no public Infra change.
