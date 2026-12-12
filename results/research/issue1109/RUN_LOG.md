# Issue #1109 run log

| step | action | result |
|---|---|---|
| Step 0 | 1 GPU, cuda:0, issue729 curvdiff_mixed, 3000 steps, seed 42 | target/c/scales written |
| Step 0 target | SHA/digest, held-out SVD32 gain | recorded |
| L3-only | level flags in RQLayer; L1/L2 Euclidean | tested |
| target wiring | new Step 0 target in trainer | GraphTarget loaded (seed 42, rank 32, valid 2052) |
| alignment | frozen Phase 1 L3 residual vs Step 0 blocks | FAILED |
| tests | full candidate suite | 76 passed |
| DDP | 4-rank gloo | DDP_OK world=4 |
| boundary | no Stage2/SID/Stage3/Stage4/R2/replay/seed | respected |
