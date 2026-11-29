# Issue #306 — VERDICT

## Mechanism

Two stratum-extension arms: LM = low+mid curvature (high cooc); LH = low+high curvature (mid
cooc); H (#305) the common control; #304's frozen strata/temperature/pool/budget/negatives. Two
1000-epoch runs.

## Results (2018 population, 24,772 rows; paired bootstrap 2,000)

| arm | P | N | C | low repair | mid repair | broken shared |
|---|---|---|---|---|---|---|
| S1 co-occurrence | 0.151744 | 0.007392 | 0.048277 | 8.708 % | 0.072 % | 18.45 % |
| S2 curvature (all) | 0.156104 | 0.007397 | 0.045757 | 8.880 % | 0.014 % | 15.86 % |
| H low-only | 0.152874 | 0.006952 | 0.045354 | 8.908 % | 0.029 % | 18.01 % |
| **LM low+mid** | 0.146900 | **0.006343** | 0.043741 | 7.316 % | 0 % | 18.92 % |
| **LH low+high** | **0.158041** | 0.007450 | **0.043237** | **9.841 %** | 0.014 % | 16.35 % |

| comparison | ΔP | 95 % CI | ΔN | 95 % CI | ΔC |
|---|---|---|---|---|---|
| LM vs H | −0.005974 | [−0.008963, −0.003149] | −0.000609 | [−0.000643, −0.000575] | −0.001613 |
| LH vs H | **+0.005167** | [+0.002341, +0.007832] | +0.000498 | [+0.000462, +0.000534] | −0.002117 |
| LM vs S1 | −0.004844 | [−0.007670, −0.002140] | −0.001049 | [−0.001087, −0.001012] | −0.004535 |
| LH vs S1 | **+0.006297** | [+0.003512, +0.009244] | +0.000058 | [+0.000008, +0.000103] | **−0.005039** |
| LH vs S2 | +0.001938 | [−0.000888, +0.004805] | +0.000053 | [+0.000007, +0.000099] | −0.002520 |

Holm (pre-registered, α=0.05): **LH vs S1 P-up p = 0.0 → rejected (significant)**; LM vs S1 p = 1.0 →
not rejected.

## Acceptance

* **Joint requirement (P significantly up, N/C point estimates not risen): FAIL for both arms.**
  LH: P significantly up (+0.006297), C **falls** (−0.005039), but **N rises** (+0.000058, CI
  [+0.000008, +0.000103] — small but significant). LM: P falls (significantly).
* Marginal effects vs H: the **high stratum** contributes **+0.005167** to P (significant) and reduces
  the broken share (16.35 % vs 18.01 %); the **mid stratum** contributes **−0.005974** to P
  (significantly negative) — its curvature positives actively hurt.

## Knowledge increment — full localization

1. **The P gain of #304's full-stratum curvature is localized to the high-difficulty stratum**:
   LH (low+high) reaches the highest P of all five arms (0.158041) and the lowest C (0.043237); the
   mid stratum's curvature instead hurts (LM 0.146900, below S1).
2. The **low stratum** contributes the N benefit (H 0.006952; LM 0.006343 the best N) and its own
   repair (LH's low-stratum repair 9.841 % is the best of the five).
3. The **N cost** tracks the high stratum (LH N 0.007450 ≈ S1/S2) — the high-stratum curvature's P
   gain comes with a small, significant N increase (+5.8e-5 vs S1).
4. No stratum combination satisfies the strict joint criterion (P up, N/C not risen): the tradeoff is
   intrinsic to the curvature positives in the high stratum.

## Status

Joint criterion FAIL (LH fails on N by +5.8e-5; LM fails on P). Closed as a negative result for the
acceptance, with the three-stratum localization recorded: high → P (and the broken-edge reduction);
low → N; mid → harmful to P.
