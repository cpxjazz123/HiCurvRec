# Issue #1149 run log

- 2026-12-13: INFRA_MODE = FROZEN; issue explicitly prohibits training.
- Repaired `shape_mode`/`offline_precheck` interface; precheck now runs from
  clean code.
- Aligned `model/*.py` 4/4 to `euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq/model`.
- Added `half_split_components`, `permuted_u`, trainer arm selection; added
  real optimizer-step L1 isolation test; added L1/SID array_equal check.
- Offline check: L1 mismatches 0; signed rho 0.050931; beta-zero 93.617%;
  Delta max 0.831233; readout absorbability 0.096767 (<0.10) -> INERT_READOUT.
- Tests: 9 passed; log `tests/pytest_v60.log`.
- No Stage2/SID/Stage3/Stage4/R2/replay/training; no public Infra change.
