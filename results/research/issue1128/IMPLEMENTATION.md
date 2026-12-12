# Issue #1128 implementation

- `nestedgate.py` (copied/adapted from v52) builds:
  - `Z1=G(GZ)` with the v51b component gate;
  - `Z2=Z3=Phase1 Z`.
- `NestedGraphTarget` loads three target blocks, `beta_mask` and valid masks.
- `train_rqvae.py` uses Q1/Q2/Q3 prefix readout sharing the existing `head`;
  L1/L2 are beta>0, L3 valid; equal 1/3; graph ramp/final weight unchanged.
- Auditor uses Q3/Z3 and the nested target, not the old single-target path.
- `model/*.py` is unchanged.
