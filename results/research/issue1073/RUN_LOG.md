# Issue #1073 run log

- Copied v26 to v32; added `v32_trigram.py` and trainer hook; model files 4/4 unchanged.
- Tests: 83 passed.
- Actual model: loss 1.4956e-4, L3 grad sum 0.03905; encoder/L1/L2 grads None.
- Export smoke: v26 checkpoint tokens bitwise v26.
- No Stage2/SID/Stage3/Stage4/R2.
