# Issue #1066 run log — v28 post-hoc L3 calibration (implementation only)

## Mode

`FROZEN`; implementation-only, no Stage2/SID/Stage3/Stage4/R2.

## Verification

- candidate suite: **85 passed** (1 NumPy deprecation warning);
- real v26 tokens: 264/9,922 L3 tokens switched at strength 0.1; L1/L2 changes 0;
- g=0 exact; deterministic repeated calibration;
- target digest `49c1d01c...`; model 4/4;
- export-load smoke: v26 checkpoint loads, L1 wrapper + L3 post-hoc calibration apply.

No training.
