## #327 — result: the seed-43 replicate does not confirm the sibling-L2 gain (lower bound < 0)

Seed-43 replicates of #324 (only the negative eligibility differs; no in-pool ordering):
sibS2 `stage2_c8171759…`, sibC2 `stage2_6d4ea579…`; tests 2/2. SIDs healthy (sibS2 P 0.151461/
C 0.044951; sibC2 P 0.151461/C 0.054727).

| metric | sibS2 | sibC2 |
|---|---|---|
| Top-1 | 0.242976 | 0.238818 |
| MRR | 0.378951 | 0.375986 |
| mean rank | 9.572 | 9.456 |

**Paired MRR (sibS2 − sibC2) = +0.002965, 95 % CI [−0.000820, +0.006871] → the lower bound is
below zero; the pre-registered criterion fails.**

Two-seed view: seed 42 +0.007373 [+0.003732, +0.011125] (PASS) vs seed 43 +0.002965
[−0.000820, +0.006871] (FAIL). The direction is consistent but the effect is **not robustly
replicated**: the user-sampling CI at seed 43 (±0.0038) and the between-seed drift (0.0074→0.0030)
leave it unconfirmed at the pre-registered bar. The control's codebook also varies (C 0.0472→
0.0547). New SIDs untested for real decoding (no Stage3); no curvature attribution.
Evidence: `results/research/issue327/{EVAL_327.json,VERDICT.md,tests/}`.
