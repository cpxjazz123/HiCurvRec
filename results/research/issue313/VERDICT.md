# Issue #313 — VERDICT

## Verified facts

* **Collision timeline** (per-epoch metrics stream; the aux branch activates at epoch 501 = the
  first epoch with a positive pair-stream weight):

| epoch | auxC | auxM |
|---|---|---|
| 50 (pre-aux transient) | 0.8018 | 0.7506 |
| 500 (pre-activation, healthy) | 0.0927 | 0.0922 |
| 550 (49 epochs after activation) | **0.9991** | **0.9991** |
| final (export) | 0.9729 | 0.9532 |

* **Final state**: L1 occupancy = 1 distinct code (100 % of items in one L1 bucket); L2 = 5
  (auxC) / 7 (auxM) distinct with max shares 0.66 / 0.40; L3 = 142 / 182 distinct. The encoder's
  nearest-code assignment is a single code (`nearest_distinct = 1`, mean max soft 0.99997).
  §89 measures: quant error 0.1245 / 0.1141, effective rank 6.25 / 6.00.
* **Gradient replay at the final state** (fixed 2,048-pair training batch, seed 42): native encoder
  gradient norm 0.1233 / 0.1383; aux 0.0199 / 0.0366; cosine +0.006 / −0.044. The aux/native ratio
  is 0.16–0.26 — **8–13× the 2 % budget measured at init**, because the native gradient shrank
  during training while the calibration object (init batch, control weights) was fixed.
* **Labels are not degenerate**: the frozen reference gives 172 L1 codes, mean 38.7 legal L2 per
  L1, conditional entropy 4.92 bits (max 6.55) — the aux task is not trivially concentrated.

## Conclusion

1. **The collapse is first observable after the auxiliary activation**: the SID was healthy at
   epoch 500 (0.093) and collapsed by epoch 550 (0.999); the pre-activation e50 transient
   (0.80/0.75) recovered on its own. Within the retained artifacts the aux branch is the only
   change between the two observations.
2. **Proven conditions**: temporal order; the final encoder maps every item to one nearest code;
   the labels are broad; the calibration's 2 % budget was measured at init and does not describe
   the activation-time (or later) ratio.
3. **Unidentified**: the exact mechanism and the collapse's intermediate trajectory — only the
   final checkpoint is retained; no intermediate checkpoint or soft-assignment snapshot exists.
   Whether the collapse started at activation (e501) or later within e501–e549 is not recoverable.
4. **#311 reconciliation**: the historical L2 bottleneck (conditional retention 0.30–0.34) cannot
   be tested with these SIDs — they are degenerate; no beam evidence binds to them, and the #311
   numbers are not attributable to #312.

## Falsifiable follow-up + control

* Hypothesis H: the collapse is caused by the **encoder-side** aux gradient, not by the labels or
  the head. Prediction: with a stop-gradient on the encoder for the aux branch (the head still
  learns), the exported SID keeps the baseline-level P/N/C (C ≈ 0.04–0.10) and the auxiliary
  head's held-out L2 Top-1 stays ≈0.23; the current gradient arm reproduces the collapse
  (control). A second prediction: applying the aux weight to the codebook Sinkhorn cost (not the
  encoder representation) also preserves occupancy while the head's accuracy is unchanged.
* Evidence limits: no intermediate checkpoints; the activation-time pair batch cannot be replayed
  exactly; the probe hits on the degenerate label space (Top-10 = 1.0) are not decoding gains.

Artifacts: `ANALYSIS_313.json`, `analysis_313.py`.
