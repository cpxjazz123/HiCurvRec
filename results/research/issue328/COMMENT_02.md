## #328 — result: the sibling-L2 gain is not stable across seeds; the strata flip sign

Four SIDs re-verified (sibS 2a0903da, sibC 1a209354, sibS2 b33af844, sibC2 38514ae5); the frozen
probe reproduces the published MRRs. Overall paired MRR: seed 42 +0.007373 [+0.003564,+0.011282],
seed 43 +0.002965 [−0.000860,+0.006818].

Pre-registered strata by the true target's reference-L1 legal-L2 count:

| stratum | rows | seed 42 | seed 43 |
|---|---|---|---|
| low legal-L2 | 5,218 | **+0.023022** [+0.015789,+0.030948] | **−0.014356** [−0.021409,−0.006850] |
| mid legal-L2 | 7,941 | **−0.012048** [−0.018579,−0.005261] | **+0.032686** [+0.025481,+0.040145] |
| high legal-L2 | 11,613 | **+0.013621** [+0.008476,+0.019125] | **−0.009575** [−0.015184,−0.004110] |

**The direction flips between seeds in every bucket** — the overall positive is a wash of
stratum-level sign changes, not a stable subset gain. Top-1 churn: seed 42 +2,093/−1,847; seed 43
+2,153/−2,050. No stratum offers a reproducible gain; per the acceptance rule there is **no
reproducible basis for a follow-up mechanism** from this audit. New SIDs untested for real
decoding; #323/#320 beams are historical motivation only. Evidence:
`results/research/issue328/{ANALYSIS_328.json,VERDICT.md,analysis_328.py}`.
