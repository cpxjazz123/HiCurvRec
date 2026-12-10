# Issue #1025 run log

- Read #1025; INFRA_MODE FROZEN; mechanism scope = candidate-local spectral-split
  target + tests.
- Created five candidates from Phase 1 baselines (`model/*.py` untouched).
- Built `Tk` inputs at `gain=0.01` from the Phase 3 modules (recip from #1017).
- Implemented `geokernel_phase4_spectrum.py`; `g=0` frozen loader, `g>0`
  top-8 projection + residual v23.
- Built and saved `*_phase4_coords.npz` and `*_phase4_identity.json`.
- Diagnostics (top-8 energy, Procrustes, singular values) in `DIAGNOSIS_*.json`.
- Fixed the copied trainer arm guard; full suites then 41/43/46/69/41 passed.
- DDP gloo 4-rank and single-card CUDA smoke pass for all five; capacity guard
  8 passed per candidate; `model/*.py` zero diff.
- No Stage2/SID/Stage3/Stage4 command was run.
