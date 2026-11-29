# Issue #312 — VERDICT

## Runs

* auxC `stage2_35729a2592e74e58ab8b99f5e062b06a` (curvature-weighted aux), auxM
  `stage2_4ccc54b6eb854e81b18fdd1cfff1f8e0` (co-occurrence-weighted aux); 1000 epochs, single card,
  the frozen baseline recipe; the aux branch activates together with the pair stream (epoch ≥ 500),
  weight λ = 0.4374 calibrated at init (2 % encoder-gradient budget, control weights), shared by both
  arms. The first auxC dispatch crashed on a shared-graph double backward at the activation epoch
  (epoch 501) — fixed to one combined backward and re-run; regression test added.

## Results

| measure | auxC (curvature) | auxM (co-occurrence) |
|---|---|---|
| aux head, held-out given true L1: L2 Top-1 | 0.2310 [0.2258, 0.2363] | 0.2306 [0.2254, 0.2358] |
| aux head Top-3 / Top-5 / Top-10 | 0.3946 / 0.4837 / 0.6248 | 0.3954 / 0.4856 / 0.6289 |
| probe on the **new SID**, given its own true L1: Top-1 | 0.6436 | 0.4928 |
| probe Top-3 / Top-5 / Top-10 | 0.9716 / 1.0 / 1.0 | 0.8690 / 0.9977 / 1.0 |
| SID P / N / C (#277 evaluator) | 1.0 / 1.0 / **0.9729** | 1.0 / 1.0 / **0.9532** |
| SID L2 / L3 positive retention | 0.6753 / 0.1402 | 0.5941 / 0.1121 |

## Findings

1. **The curvature weighting does not change the auxiliary L2 prediction**: held-out Top-1
   0.2310 vs 0.2306 (difference +0.0004, CIs overlapping). The co-occurrence control is
   indistinguishable.
2. **Both exported SIDs collapsed**: P = N = 1.0 and C = 0.9729 / 0.9532 (vs the frozen baseline
   0.043). At epoch 500, before the aux branch activated, the raw collision was 0.100; the collapse
   appears with the aux activation. The probe "gain" on auxC (0.6436 vs 0.4928) measures a
   degenerate label space (Top-10 = 1.0 in both arms), not a usable SID.
3. The mechanism is **rejected at the SID level**: both SIDs fail the §89 collision gate (0.4) and
   cannot be tested in Stage3 (this Issue does not train Stage3). The auxiliary gradient direction
   (encoder must encode the *target's* conditional L2 while the L1 is given) destroys item
   discrimination in the quantization; the weight source (curvature vs cooc) is irrelevant to this
   failure.

## What remains untested

* Any Stage3 effect of the conditional-L2 supervision: impossible with collapsed SIDs; a redesign
   that preserves codebook diversity (e.g., stop-gradient to the encoder, aux weight on the code
   embeddings instead of the encoder, or a much smaller budget) would be a new mechanism.
* The claim that curvature-weighted transitions improve L2 predictability: refuted in this
   implementation (no difference from the matched co-occurrence control).

Artifacts: `AUX_TABLE_312.npz/.json`, `CALIBRATION_312.json`, `EVAL_312.json`, `patch_k312.py`,
`build_aux_312.py`, `calibrate_312.py`, `eval_312.py`, `tests/test_aux_312.py`; per-arm metrics
records at `results/stage2_RQ-VAE/<arm>/stage2_metrics/<sid_sha256>.json`.
