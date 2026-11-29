## #312 — result: the curvature-weighted conditional-L2 aux supervision collapses the SID

**Runs**: auxC `stage2_35729a25…`, auxM `stage2_4ccc54b6…` (1000 epochs, the frozen recipe; the aux
branch activates with the pair stream at epoch ≥ 500; shared λ = 0.4374 calibrated at init to a 2 %
encoder-gradient budget; the first dispatch crashed on the shared-graph double backward at epoch
501 — fixed and re-run with a regression test).

| measure | auxC (curvature) | auxM (co-occurrence) |
|---|---|---|
| aux head held-out, given true L1: L2 Top-1 | 0.2310 [0.2258, 0.2363] | 0.2306 [0.2254, 0.2358] |
| aux head Top-3 / Top-5 / Top-10 | 0.3946 / 0.4837 / 0.6248 | 0.3954 / 0.4856 / 0.6289 |
| probe on the new SID, given its own true L1: Top-1 | 0.6436 | 0.4928 |
| SID P / N / C (#277) | 1.0 / 1.0 / **0.9729** | 1.0 / 1.0 / **0.9532** |

**Findings**: (1) the curvature weighting does not change the aux L2 prediction (Top-1 difference
+0.0004, CIs overlapping); (2) **both exported SIDs collapsed** (P=N=1.0, C≈0.95–0.97; the raw
collision was 0.100 at epoch 500 before the aux branch activated); (3) the mechanism is rejected at
the SID level — both fail the §89 collision gate and cannot enter Stage3; the probe "gain" measures a
degenerate label space (Top-10 = 1.0 in both arms), not a usable SID.

The auxiliary gradient direction (encoder must encode the target's conditional L2 while the L1 is
given) destroys item discrimination in the quantization; the weight source is irrelevant to the
failure. Any Stage3 effect remains untested; a redesign preserving codebook diversity would be a new
mechanism. Evidence: `results/research/issue312/{EVAL_312.json,VERDICT.md,AUX_TABLE_312.*,CALIBRATION_312.json,tests/}`.
