# Issue #328 — VERDICT

## Verified identities and reproduction

* Four SIDs: sibS 2a0903da (L1 195, C 0.042733), sibC 1a209354 (184, 0.047168), sibS2 b33af844
  (192, 0.044951), sibC2 38514ae5 (189, 0.054727); all hashes re-verified; the frozen probe
  protocol reproduces the published MRRs (0.383420 / 0.376048 / 0.378951 / 0.375986).

## Overall paired MRR (same held-out rows, user bootstrap)

| seed | mean | 95 % CI | Top-1 (sib vs ctrl) |
|---|---|---|---|
| 42 | +0.007373 | [+0.003564, +0.011282] | 0.246165 vs 0.236234 |
| 43 | +0.002965 | [−0.000860, +0.006818] | 0.242976 vs 0.238818 |

## Pre-registered strata (the true target's reference-L1 legal-L2 count)

| stratum | rows | seed 42 | seed 43 |
|---|---|---|---|
| pool covered | 24,734 | +0.007433 [+0.003846, +0.011169] | +0.002888 [−0.001092, +0.006810] |
| **low legal-L2** | 5,218 | **+0.023022** [+0.015789, +0.030948] | **−0.014356** [−0.021409, −0.006850] |
| **mid legal-L2** | 7,941 | **−0.012048** [−0.018579, −0.005261] | **+0.032686** [+0.025481, +0.040145] |
| **high legal-L2** | 11,613 | **+0.013621** [+0.008476, +0.019125] | **−0.009575** [−0.015184, −0.004110] |

* **The stratum directions flip between seeds in every legal-L2 bucket** (low +0.023→−0.014;
  mid −0.012→+0.033; high +0.014→−0.010). The overall positive point estimate both seeds is a wash
  of stratum-level sign changes, not a stable subset gain.
* Top-1 gained/lost users: seed 42 +2,093/−1,847 (net +246); seed 43 +2,153/−2,050 (net +103) —
  small nets relative to the ~4k churn.
* The two seeds' user samples are the same users/rows (not independent models); the between-seed
  differences plus the within-seed user CIs leave the effect unconfirmed.

## Discussion

No stratum offers a reproducible gain; the exploratory strata are not confirmatory. The four new
SIDs' #277 P/N/C are all within the healthy range but vary (C 0.0427–0.0547); no real decoding
evidence exists for them (#323/#320 beams are historical and only motivational). Per the acceptance
("only suggest a follow-up mechanism with reproducible evidence"), there is **no reproducible
basis for a follow-up mechanism** from this audit; the sibling eligibility line should be recorded
as directionally suggestive but unstable, and a Stage3 test of sibS remains the only way to see a
real effect (untested; not run here).

## Limits

Exploratory strata; one probe protocol; four SIDs (one per seed/arm); the strata counts use the
frozen reference SID; the probe is not real decoding.

Artifacts: `ANALYSIS_328.json`, `analysis_328.py`.
