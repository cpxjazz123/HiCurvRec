# Issue #1151 run log

- 2026-12-13: INFRA_MODE = FROZEN; no training/Stage3 rerank/tuning.
- Built external `frozen_delta.npz` from frozen Phase-1 residual; SHA
  `e5b56f13...`; trainer now loads it and never builds Delta from live `r`.
- Added `direction_precheck.py`: cos -0.717233 <0.9; non-absorbable
  0.935740/0.903233; P0 9.18e-19; collapse threshold 0.096239.
- Added frozen-target two-step stability, direction/collapse, skipif tests.
- Tests: 14 passed; no training.
- Updated #1148 manifest `superseded_by` pointer.
