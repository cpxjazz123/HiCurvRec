# Issue #333 — VERDICT

## Question

Does the #332 random-replacement recall gain survive a **second matched random table**? The only
change: the random sampling table's seed (20261131 instead of 20261130); the #332 actually-matched
880 positions, candidate eligibility, strata quotas, anchors, negatives and unmatched positions are
frozen. Two pre-registered Stage2 seeds (42, 43).

## Tables

The new table preserves the 880/925 matched quota (as #332); it differs from #332's random table in
562/39,540 slots (the random identities change; anchors and negatives identical).

## Stage3 (paired, same test users, n = 24,772)

| seed | weighted | old random (#332) | **new random (#333)** | weighted vs new random Δ | 95 % CI | p |
|---|---|---|---|---|---|---|
| 42 | 0.089496 | 0.080292 | **0.086025** | +0.003472 | [+0.000484, +0.006741] | 0.014 |
| 43 | 0.077507 | 0.100719 | **0.088406** | **−0.010899** | **[−0.013887, −0.007912]** | 1.0 |

Random-table variance (old vs new random): seed 42 **+0.005732** [+0.002704, +0.008639]; seed 43
**−0.012312** [−0.015260, −0.009123] — the random table's seed contributes up to 0.012 to recall.

## Layers

The correct L1-in-beam tracks the recall ranking in every arm: seed 42 weighted 0.2471 vs new random
0.2367 vs old random 0.2253; seed 43 new random 0.2471 vs weighted 0.2196 vs old random 0.2775.
The item top-10 equals the recall by construction.

## Conclusion

* **The pre-registered primary (seed 43: the weighted's advantage over the new random table, 95 %
  CI lower > 0) FAILS**: Δ −0.010899, CI [−0.013887, −0.007912] — the weighted curvature does *not*
  beat the second random table at seed 43; the random replacement still wins there.
* The weighted-vs-random direction still flips across seeds (+0.0035 at seed 42, −0.0109 at seed
  43), so **no robust curvature-specific benefit** — consistent with #332.
* The random tables themselves differ significantly (±0.012): #332's seed-43 high score (0.100719)
  was partly table-specific (the second table 0.0884, still above the weighted). The
  **"random replacement can match or beat the weighted curvature"** result holds in direction at
  seed 43 across both tables, but its magnitude is table-dependent.

## Limits

Two random tables, two seeds, one run each; the quota 880/925; the Stage3 seed protocol-fixed; the
user intervals are within-seed.

Artifacts: `TABLES_333.json`, `STAGE2_RESULTS.json`, `STAGE3_RESULTS.json`, `EVAL_333.json`,
`LAYERS_333_SEED42/43.json`, `build_tables333.py`, `analysis_333.py`; R2 archives per arm.

## R2 archives (§6b)

r2:genrec/130/ (brR2), r2:genrec/131/ (brR243); decode traces rank_mismatches = 0.
