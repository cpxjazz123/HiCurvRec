# Issue #1070 run log

- Copied v26 to v30; added `v30_l3usage.py` and trainer hook; model files 4/4 unchanged.
- Tests: 83 passed (v26 76 + v30 7).
- Actual model: usage loss 2.03e-5; L3 grad only; encoder/L1/L2 grads None.
- Export smoke: v26 checkpoint tokens bitwise v26.
- No Stage2/SID/Stage3/Stage4/R2.
