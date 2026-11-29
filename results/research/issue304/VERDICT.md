# Issue #304 — VERDICT

## Mechanism

The #302 missed-positive pool (the training positives whose L1 prefixes differ under the frozen B
SID) with the **frozen L1 difficulty strata**: the difficulty = 1 − Σ_codes min(p_i, p_j) from the
frozen B checkpoint's L1 soft assignments (softmax(−d²/T), T = the median nearest-code squared
distance = 0.00553899, frozen), and the candidates' terciles (cuts 0.86352 / 0.97803). Both arms
share the strata, the pool, the per-stratum budget (K = 4 round-robin) and the extra negatives;
only the in-stratum order differs: the co-occurrence count (S1) vs the conditional BFS curvature
(S2, HIGHER; missing → the co-occurrence fallback). The signal changes 23,192 of 31,072 slots
(74.6 %) — the branches genuinely differ.

## Results (2018 population, 24,772 rows; paired bootstrap 2,000)

| arm | P | N | C |
|---|---|---|---|
| S1 co-occurrence | 0.151744 | 0.007392 | 0.048277 |
| **S2 curvature-in-strata** | **0.156104** | 0.007397 | **0.045757** |

| comparison (S2 vs S1) | ΔP | 95 % CI | ΔN | 95 % CI | ΔC |
|---|---|---|---|---|---|
| | **+0.004360** | **[+0.001494, +0.007226]** | +0.0000044 | [−0.0000386, +0.0000509] | **−0.002520** |

## Strata diagnostics (the independent validation positives, 20,913 missed edges)

| stratum (tercile) | edges | S1 repair | S2 repair |
|---|---|---|---|
| low difficulty | 6,971 | 8.708 % | **8.880 %** |
| mid difficulty | 6,971 | 0.072 % | 0.014 % |
| high difficulty | 6,971 | 0 % | 0 % |

The repair is concentrated in the **low-difficulty** stratum; neither arm repairs the high-difficulty
missed edges at all. The originally L1-shared positives broken apart: S1 18.45 % (712/3,859), **S2
15.86 % (612/3,859)** — S2 preserves ~100 more shared edges, consistent in sign with the +0.00436
overall P gain (the reconciliation is by construction: the net shared-edge change and the P change
move together under the same definition).

## Acceptance (the issue's combined criteria)

* **U3_P: PASS** — ΔP = +0.004360 with the 95 % CI lower bound +0.001494 > 0. **The first
  statistically significant positive P result from the curvature signal in this series** (after
  #178, #291–#295, #300–#304's earlier placements).
* **U3_C: PASS** — ΔC = −0.002520.
* **U3_N: FAIL** — the point estimate is +0.0000044 (N rises by 0.06 %), the CI straddles zero.

The issue requires all three; the combined acceptance therefore **fails by 4.4e-6 in N**, while the
primary P test passes significantly and C improves.

## Knowledge increment

The curvature signal **does** work for P once the candidates are compared **within the frozen L1
difficulty strata** (CONGREGATE's difficulty-vs-signal separation): +0.00436 significant on P, −0.0025
on C, and 100 fewer broken L1 positives — the first constructive result of the series. The effect is
localised to the low-difficulty stratum (8.88 % vs 8.71 % repair), and the high-difficulty missed
edges are untouched by any arm. The N cost (+4.4e-6) is practically zero but strictly above the
frozen criterion.

## Status

U3_P PASS, U3_C PASS, U3_N FAIL (by 4.4e-6). Closed as a **negative result under the combined
criterion** with the first significant positive P finding recorded as the series' key constructive
evidence.
