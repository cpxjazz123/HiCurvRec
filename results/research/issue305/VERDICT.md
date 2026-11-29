# Issue #305 — VERDICT

## Mechanism

The hybrid branch: #304's frozen strata/temperature/pool/budget/anchors/negatives; the low-stratum
slots follow S2's curvature order, the mid/high strata follow S1's co-occurrence order. One new
1000-epoch run; S1/S2 reused.

## Results (2018 population, 24,772 rows; paired bootstrap 2,000)

| arm | P | N | C | low-stratum repair | broken shared |
|---|---|---|---|---|---|
| S1 co-occurrence | 0.151744 | 0.007392 | 0.048277 | 8.708 % | 18.45 % |
| S2 curvature (all strata) | **0.156104** | 0.007397 | 0.045757 | 8.880 % | **15.86 %** |
| **H hybrid (low only)** | 0.152874 | **0.006952** | **0.045354** | **8.908 %** | 18.01 % |

| comparison | ΔP | 95 % CI | ΔN | 95 % CI | ΔC |
|---|---|---|---|---|---|
| H vs S1 (primary) | +0.001130 | [−0.001736, +0.004039] | **−0.000440** | [−0.000476, −0.000405] | **−0.002923** |
| H vs S2 | −0.003229 | [−0.005974, −0.000484] | −0.000445 | [−0.000486, −0.000403] | −0.000403 |

## Acceptance

* **V3_P: FAIL** — ΔP = +0.001130 with the CI containing zero (the primary criterion is not met).
* **V3_N: PASS** — N **falls** by −0.000440 (CI entirely negative; the best N of the three arms).
* **V3_C: PASS** — C −0.002923 (the lowest of the three arms).

## Knowledge increment — the strata decomposition

1. The **low stratum alone** reproduces S2's low-stratum repair (8.908 % vs 8.880 %) and delivers the
   **best N** (0.006952) and **best C** (0.045354) of the three arms — the N/C improvements come from
   the low-difficulty curvature choices.
2. **S2's significant P gain (+0.004360) and its broken-share reduction (15.86 % vs 18.45 %, −100
   edges) came from the mid/high-strata curvature choices** — the hybrid, restricted to the low
   stratum, loses both (P +0.0011 insignificant; broken 18.01 %).
3. The N cost of S2 (+4.4e-6, the #304 failure) is likewise attributable to the mid/high strata: the
   low stratum's N effect is negative (better).

## Status

V3_P FAIL, V3_N PASS, V3_C PASS → the combined criterion fails on P. Closed as a negative result for
the acceptance, with the strata decomposition recorded: low stratum → N/C; mid/high strata → P (and
the broken-edge reduction, and the N cost).
