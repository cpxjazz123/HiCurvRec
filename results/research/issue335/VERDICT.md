# Issue #335 — VERDICT

## Groups (all 16, five-piece vs the R2 ledger)

| R2 | arm | St2 seed | SID=ledger | ckpt=ledger | trace=ledger | trace identity | R@10 |
|---|---|---|---|---|---|---|---|
| 116 | brM2 | 42 | ✓ | ✓ | ✓ | ✓ | 0.080817 |
| 117 | brLH | 42 | ✓ | ✓ | ✓ | ✓ | 0.078274 |
| 118 | rgeo | 42 | ✓ | ✓ | ✓ | ✓ | 0.080656 |
| 119 | base | 42 | ✓ | ✓ | ✓ | ✓ | 0.084491 |
| 120 | rq | 42 | ✓ | ✓ | ✓ | ✓ | 0.081665 |
| 121 | beh (gen A) | 42 | ✗ | ✗ | ✗ | ✓ | 0.103585 |
| 122 | beh (gen B, listed separately) | 42 | ✗ | ✗ | ✗ | ✓ | 0.103585 |
| 123 | beh (gen C) | 42 | ✓ | ✓ | ✓ | ✓ | 0.103585 |
| 124 | brW | 42 | ✓ | ✓ | ✓ | ✓ | 0.089496 |
| 125 | brW43 | 43 | ✓ | ✓ | ✓ | ✓ | 0.077507 |
| 126 | brS243 | 43 | ✓ | ✓ | ✓ | ✓ | 0.077063 |
| 127 | brS143 | 43 | ✓ | ✓ | ✓ | ✓ | 0.076659 |
| 128 | brR | 42 | ✓ | ✓ | ✓ | ✓ | 0.080292 |
| 129 | brR43 | 43 | ✓ | ✓ | ✓ | ✓ | 0.100719 |
| 130 | brR2 | 42 | ✓ | ✓ | ✓ | ✓ | 0.086025 |
| 131 | brR243 | 43 | ✓ | ✓ | ✓ | ✓ | 0.088406 |

121/122 are earlier `beh` generations whose archived hashes differ from the local latest run
(listed separately per the issue); 123 matches. The main cohort: the 9 seed-42 groups
{116,117,118,119,120,121,124,128,130}.

## Predictability (the frozen predictor: the anchor→L1 transitions + the frequency prior, α=0.5,
Top-20; the L2 conditional transition given the true L1, the same smoothing; the training-only
counts, the independent valid population)

| R2 | L1 Top-20 hit | freq-only base | gain | L2 MRR gain |
|---|---|---|---|---|
| 116 | 0.4964 | 0.3228 | +0.1736 | +0.0811 |
| 117 | 0.4933 | 0.3344 | +0.1589 | +0.0901 |
| 118 | 0.4740 | 0.3016 | +0.1724 | +0.0975 |
| 119 | 0.5036 | 0.3850 | +0.1186 | +0.0222 |
| 120 | 0.4313 | 0.2418 | +0.1895 | +0.0898 |
| 121 | 0.5083 | 0.3200 | +0.1883 | +0.0812 |
| 124 | 0.4743 | 0.3008 | +0.1735 | +0.0902 |
| 128 | 0.5121 | 0.3159 | +0.1961 | +0.0911 |
| 130 | 0.4814 | 0.3145 | +0.1669 | +0.0985 |

## Beam traces and the decoding identity

* The full-SID-in-beam share × the conditional item hit equals Recall@10 **exactly** in all 9
  main groups (e.g. 124: 0.1124 × 0.7963 = 0.0895; 121: 0.1247 × 0.8310 = 0.1036) — the
  reconcilable decoding identity.
* The same-sample L2 pairing (the rows where both groups preserve the true L1) is in
  `ANALYSIS_335.json` (`same_sample_l2_pairs`); the pairwise L2 differences are small
  (−0.017…+0.062) and do not track the L2 predictability ordering.

## Associations (the 9 main groups)

| relation | Spearman ρ | p |
|---|---|---|
| L1 Top-20 gain vs L1-in-beam | 0.167 | 0.668 |
| L2 MRR gain vs L2\|L1 | −0.017 | 0.966 |
| L1-in-beam vs Recall@10 | 0.600 | 0.088 |
| **full-SID vs Recall@10** | **0.895** | **0.001** |
| L1 gain vs Recall@10 | 0.017 | 0.966 |

Leave-one-series-out: the L1 gain vs L1-in-beam = 0.607 (drop the baselines), 0.048 (drop the
behaviour arm), −0.500 (drop the 6 curvature arms, n=3) — **the direction is not stable across the
series**; the full-SID vs recall stays 0.85–1.0.

## Conclusion

* The pre-frozen predictability metrics (the L1 Top-20 gain, the L2 MRR gain over the
  frequency-only baseline) are **not associated** with the corresponding beam-step survival or the
  recall across the matched series; the LOSO shows no consistent direction.
* The only strong relation is the decoding identity (the full-SID-in-beam × the conditional item
  hit = Recall@10); the L1-in-beam → recall relation is suggestive (0.6, p 0.088) but not
  significant.
* Per the issue's criterion (a consistent direction across the matched series **and** the
  corresponding step's survival advantage transferring to the final hit) — **no Stage2 diagnostic
  is recommended** from these predictability metrics. The boundary: 9 main groups, the single
  frequency/smoothing budget, the 24,772-row population; the 121/122 generations are listed
  separately.

## Limits

The predictor is one fixed smoothing (α=0.5, Top-20) on the training counts; the trace-based
survival uses the archived decode traces (the rank_mismatches 0 reproducibility was verified);
the per-group samples are not independent models.

Artifacts: `ANALYSIS_335.json`, `analysis_335.py`, `RUN_LOG.md`, `HYPOTHESES.json`.
