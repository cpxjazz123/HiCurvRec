# Issue #1075 run log

- Copied v26 to v33; added `v33_l3target.py` and L3 target loss; model files 4/4 unchanged.
- Tests: 82 passed.
- Residual: norm 11.1829, matrix symmetric/zero-diag/rank 32, eigen min -1.8235.
- Actual model: L3 loss 3.4195e-5, L3 grad only; encoder/L1/L2 grads None.
- Export smoke: v26 checkpoint tokens bitwise v26.
- No Stage2/SID/Stage3/Stage4/R2.
