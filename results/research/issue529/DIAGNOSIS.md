# Issue #529 diagnosis — the prefix gain is real; the fourth code is the leak

## Phenomenon (#528, verified, same 24,772 rows)
GeoAlignRQ kept the Euclidean backbone byte-identical and moved the geometry to
the readout. It set the line's prefix records (L1 13,957 = +1,456 vs graphm3;
L2 5,591 = +1,194; L3 3,715 = +479) and the cleanest SID (collision 0.0589,
occupancy 241/256/256), yet finished at 2,218 hits because the 4th-code
collision slot lost **1,497** rows (graphm3 768).

## Competing explanations for the 4th-code loss
- **A. Dual supervision collapses q3.** `head(q1+q2) ≈ Y_M` and
  `head(q1+q2+q3) ≈ Y_M` were optimised together; subtracting them forces
  `head(q3) ≈ 0`. `audit_loss_prefix 0.083170` vs `audit_loss_full 0.082674`
  (difference 5e-4) is direct evidence that q3 added almost nothing.
- **B. Popular core items collapse.** Triangle-motif coordinates of hot core
  items are close; the centripetal pull puts them in the same (L1,L2) and then
  the same (L1,L2,L3) bucket, so 40.3% of L3 survivors die at the 4th code.
- **C. The 4th code is inherently unpredictable.** Then no auxiliary loss can
  move it; this is the null.
- **D. Code capacity is exhausted.** Refuted by the healthy global collision
  (0.0589) and occupancy 241/256/256; the problem is local, not global.

A and B are complementary and both predict that splitting the roles (prefix
only for the motif target, leaf residual for bucket separation) should lower
the 4th-code loss without giving up the prefix gains.

## Six pre-training questions
1. **Phenomenon:** best prefix survival in the line, worst 4th-code loss.
2. **Most likely cause:** q3 was never asked to be different from q1+q2, and
   same-prefix leaves have no repulsion.
3. **Discriminating evidence:** `audit_loss_prefix ≈ audit_loss_full`; the
   collision is concentrated in large same-prefix buckets (to be measured by
   `max_collision_bucket` and the dispersion trajectory).
4. **Causal path:** prefix-only geodesic motif loss preserves L1/L2; the
   continuous leaf residual `encoded − (q1+q2).detach()` receives a scale-free
   cosine repulsion inside each (L1,L2) bucket, so q3 is pushed apart while the
   encoder stays free to preserve reconstruction.
5. **Falsifiable prediction:** 4th-code loss falls toward the Euclidean 768
   while L1/L2/L3 stay near the #528 levels; if the verified run is still
   ≤ 2,468, the 4th code is capacity-bound and generation nine closes.
6. **Forbidden:** sweeps, seeds, ablations. One frozen run.

## Numeric hazards
- Using `q3` (two nested STEs) gives zero gradient to the encoder and to the
  codebooks; the continuous residual with a detached prefix is required.
- Cosine normalisation must not inflate `|r3|`: the unit vector makes the loss
  0-homogeneous, and the tangential test enforces `⟨∇L, r⟩ = 0`.
