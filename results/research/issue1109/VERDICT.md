# Issue #1109 verdict - COMPLETED (negative stop)

| audit item | repair | evidence | status |
|---|---|---|---|
| D1 Step 0 calibration | single-GPU 3000-step mixed calibration; new c/scales/target | `calibration/mixed_curvdiff_stats.json` | PASS |
| D2 L3-only | level flags; L1/L2 Euclidean | `test_mixedselect.py` | PASS |
| D3 four-block alignment | residual vs Step 0 target blocks | `alignment.json` | **FAIL -> STOP** |
| D4 zero-curvature control | L3-only c=0 equals Phase 1 Euclidean | `test_mixedselect.py` | PASS |
| target wiring | new Step 0 target identity | trainer + test | PASS |
| codebook 256 | fixed 256/256/256 | test | PASS |
| only layers.py model diff | model hashes | `MODEL_DIFF.json` | PASS |
| tests | 76 passed | `TEST_LOG.txt` | PASS |
| DDP | 4-rank gloo | `ddp_smoke.log` | PASS |
| no Stage2/SID/Stage3/Stage4/R2 | run log | PASS |

Decision: **STOPPED_ALIGNMENT_FAILED**.  The repair work is complete, but the
pre-registered alignment condition fails; do not run Stage2/Stage3 for this
direction.
