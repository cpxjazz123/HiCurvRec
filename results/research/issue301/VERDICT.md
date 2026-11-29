# Issue #301 — VERDICT

## Arms

A native (`beh_rq`, SID a4aae887…); B the #300 co-occurrence branch (5d232671…); C the recency
order (SID 95a96a91…); D the coverage reallocation (SID 9e5d304f…) (donors give 2, 767 entrants take 2 and 5,553 take 1, the
distinct-positive budget equals B's 14,172); E the hard negatives by the native checkpoint's L1
prefix (SID e946e48a…). C/D/E are single-variable departures from B; all run 1000 epochs with the frozen protocol.

## Results (2018 population, 24,772 rows; paired bootstrap 2,000)

| arm | P | N | C | distinct L2 |
|---|---|---|---|---|
| A native | 0.153439 | 0.007450 | 0.046362 | 6,658 |
| B co-occurrence | 0.155781 | 0.007080 | 0.043540 | 6,826 |
| C recency | 0.153359 | 0.007247 | 0.043741 | 6,781 |
| D coverage | 0.154368 | 0.007440 | 0.055533 | 6,595 |
| E hard negatives | 0.152349 | 0.006898 | 0.041524 | 6,758 |

| comparison | ΔP | 95 % CI | ΔN | 95 % CI | ΔC |
|---|---|---|---|---|---|
| B vs A | +0.002341 | [−0.000607, +0.005370] | −0.000370 | [−0.000420, −0.000318] | −0.002822 |
| C vs B | −0.002422 | [−0.005331, +0.000323] | +0.000168 | [+0.000122, +0.000213] | +0.000202 |
| D vs B | −0.001413 | [−0.004198, +0.001494] | +0.000361 | [+0.000318, +0.000404] | +0.011994 |
| E vs B | −0.003431 | [−0.006297, −0.000727] | −0.000182 | [−0.000233, −0.000135] | −0.002016 |

## Holm correction (family alpha 0.05)

| test | p | threshold | rejected |
|---|---|---|---|
| E vs B, N down | **0.000** | 0.0167 | **yes** |
| D vs B, P up | 0.828 | 0.025 | no |
| C vs B, P up | 0.958 | 0.050 | no |

## Verdict

* **C (recency)**: FAIL — no P improvement (ΔP −0.002422, CI contains 0 or negative), N slightly up.
* **D (coverage)**: FAIL — no P improvement and the collision C rises by +0.011994.
* **E (hard negatives)**: the **N objective succeeds** (ΔN −0.000182, the only Holm-rejected test,
  p = 0.000; C also falls by −0.002016), but the **P non-inferiority fails** (ΔP −0.003431; the CI
  lower bound −0.0063 is well below the frozen −0.002 margin). Under the issue's combined
  criteria the E test fails.
* **B vs A** reproduces #300 (ΔP +0.002341 [−0.000607, +0.005370]) and adds a significant N
  reduction (−0.000370, CI entirely below zero) and a C reduction (−0.002822).

## Knowledge increment

1. The **hard-negative ordering is a real N mechanism**: it is the only test in this issue rejected
   by Holm (p = 0) and it also lowers C — but it buys N with P (a genuine P/N trade-off), and the P
   loss exceeds the pre-registered margin.
2. The **recency ordering and the coverage reallocation are inert** for P (and the coverage
   reallocation damages C, +0.012), so the co-occurrence branch's modest P gain is not attributable
   to recency or anchor coverage.
3. The co-occurrence branch itself (B) now shows a significant N reduction and a C reduction vs the
   native with a positive-but-insignificant P trend — the only configuration in this series with a
   measurable (non-P) multi-metric gain.

## Status

All three primary tests fail on their combined criteria (C/D on P; E on the P non-inferiority);
E's N component passes with Holm. Closed as a **negative scientific result** for the three
mechanisms, with the N effect and the P/N trade-off recorded.
