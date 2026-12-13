# Issue #1152 run log

- 2026-12-13: INFRA_MODE = FROZEN; no training/Stage3 rerank/tuning.
- Wired `W.collapse_gate` into each epoch with `collapse_ratio` logging and
  `COLLAPSE` abort below `0.7*mean||r0||`.
- Changed direction gate to `abs(cos) < 0.9`; unified on
  `W.direction_cosine`; negative tests added.
- Unified frozen target SHA `f1ea4cc2...`; recomputed all module hashes.
- Tests: 15 passed; direction precheck PASS; no training.
