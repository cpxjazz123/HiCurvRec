# Issue #1030 run log

- Read #1030; INFRA_MODE FROZEN; scope = Phase 5 degenerate-subspace candidates.
- Created five candidates from Phase 1 baselines (`model/*.py` untouched).
- Wrote `geokernel_phase5_degen.py`: fixed `REL_GAP_TOL=0.01`, `P_deg` from
  near-degenerate groups, `T_new = P_deg T0 + (I−P_deg) Tk`; `g=0` frozen loader.
- Reused the calibrated `Tk` from #1027 (gain 0.116–0.468, fallback rows recorded).
- Built targets; `g=0` digests equal Phase 1 5/5.
- Diagnostics: recip degen 30 (near 28), energy 0.9229, separated 2; full table in
  `DIAGNOSIS.md`.
- Tests 51/53/56/71/51; DDP, CUDA, guards pass; `model/*.py` zero diff.
- No Stage2/SID/Stage3/Stage4 command was run.
