## #305 — acceptance frozen; one hybrid arm (curvature only in the low-difficulty stratum)

Acceptance V1–V3 in `results/research/issue305/RUN_LOG.md`; body sha `1e8fe9837716d59b`.

The hybrid reuses #304's frozen strata (T = 0.00553899, cuts 0.86352 / 0.97803), pool, budget,
anchors and item-by-item extra negatives; the only change is the per-stratum order: the low stratum
takes S2's curvature order, the mid/high strata take S1's co-occurrence order. Primary: vs S1, P with
the paired CI lower > 0 and N/C not risen; vs S2 the retained gain is reported with the per-stratum
repair rates and the broken-share reconciliation.
