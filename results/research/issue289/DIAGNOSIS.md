# Issue #289 — the #287 R3 STE audit (before R01)

Data: the persisted `pair_calibration` events of the #287 runs (the same script, same batches, same
model state recipe) — replayed, not re-measured.

| run | lambda | pair grad L1 codebook | pair grad encoder | recon grad L1 codebook | recon grad encoder | weighted encoder pair | weighted / encoder recon |
|---|---|---|---|---|---|---|---|
| #287 R1 (no STE) | 1.1750580110755924e-06 | 0.15862634 | 0.0 | 9.72e-06 | 0.00029271 | 0.0 | 0.0 |
| #287 R3 (STE) | 2.026635139922951e-06 | 0.08785468 | 0.02678607 | 9.72e-06 | 0.00029271 | 5.43e-08 | **1.85e-04 (0.0185 %)** |

## The R3's failure, mechanically

The R3's single `lambda` was calibrated as `budget * min(ratio)` over the **codebooks only**
(`min_i recon_i / pair_i`). The L1 codebook's reconstruction gradient (9.72e-06) is 30× smaller than
the encoder's (2.93e-04), so the L1 codebook bound the budget: its weighted pair gradient was
`2.027e-06 * 0.08785 = 1.78e-07` = 1.83 % of its own recon (≈ the intended 2 %), while the encoder's
was `2.027e-06 * 0.02679 = 5.43e-08` = **0.0185 %** of its own recon — 108× below budget. The encoder
was behaviourally starved; the R3's final-drift record C = 0.156 (worse than R1's 0.151, worse than the
frozen 0.1511) is consistent with the codebook-side-only movement.

## The falsifiable difference of R01

Per-module budgets: `q = stopgrad(c1) + βc·(c1 − stopgrad(c1)) + βe·(z − stopgrad(z))`, each scale
calibrated to 2 % of that module's **own** reconstruction gradient:

* `βc = 0.02 · 9.72e-06 / 0.0879   ≈ 2.21e-06` → the codebook at 2.0 % (as before),
* `βe = 0.02 · 2.927e-04 / 0.0268  ≈ 2.18e-04` → the encoder at 2.0 % (**108× the R3's 0.0185 %**).

The forward stays the real hard selected codeword (bit-exact, tested); the loss form, the pairs, the
margin and the protocol are the #287 R1's.  The only changed quantity is the module-wise gradient
routing — so a P/N/C change is attributable to the encoder-side movement.
