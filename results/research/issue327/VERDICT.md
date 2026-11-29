# Issue #327 — VERDICT

## Implementation

* Two seed-43 replicates of #324 (the only between-arm factor = the negative eligibility; no
  in-pool ordering): `TIGER_2018_sibS2_rq` (`stage2_c8171759…`) and `TIGER_2018_sibC2_rq`
  (`stage2_6d4ea579…`). The trees differ from #324 only in SEED 42→43, ARM_NAME/VARIANT; the
  negatives tables and everything else are identical. Tests 2/2.
* SIDs healthy: sibS2 P 0.151461 / N 0.006997 / C 0.044951 (occ 192/250/256); sibC2 P 0.151461 /
  N 0.007188 / C 0.054727 (189/246/256).

## Probe result (the frozen #324 protocol, held-out, true L1 given, own-SID labels)

| metric | sibS2 | sibC2 |
|---|---|---|
| Top-1 | 0.242976 | 0.238818 |
| Top-3 | 0.423341 | 0.414662 |
| Top-5 | 0.519135 | 0.522485 |
| Top-10 | 0.668860 | 0.676288 |
| MRR | 0.378951 | 0.375986 |
| mean rank | 9.572 | 9.456 |

**Paired MRR (sibS2 − sibC2) = +0.002965, 95 % CI [−0.000820, +0.006871] — the lower bound is
below zero: the pre-registered criterion FAILS.**

## Two-seed comparison

| seed | sibS MRR | sibC MRR | paired gain [95 % CI] | verdict |
|---|---|---|---|---|
| 42 (#324) | 0.383420 | 0.376048 | +0.007373 [+0.003732, +0.011125] | PASS |
| 43 (#327) | 0.378951 | 0.375986 | +0.002965 [−0.000820, +0.006871] | FAIL |

* The **direction is consistent** (positive both seeds) but the second seed's gain shrinks to
  +0.0030 and its CI includes zero → the eligibility effect is **not established at the
  pre-registered bar**; it is not robustly replicated under the strict criterion.
* Separating the uncertainties: the user-sampling CI at seed 43 is ±0.0038 (the main source of the
  overlap); the finite-seed limitation is the between-seed variation of the point estimates
  (0.0074 vs 0.0030), which the two-seed design cannot resolve. The control's codebook also varies
  (C 0.0472 → 0.0547).
* Both new SIDs are marked untested for real decoding (no Stage3); #323's beam is design motivation
  only.

## Conclusion

The sibling-L2 eligibility gain is directionally reproducible but statistically fragile: one seed
meets the criterion, the second does not. On this evidence the effect should be recorded as
**not confirmed**; a larger seed budget (beyond the §19g single-run policy) or a stronger
within-seed effect would be needed. No Stage3 run; no curvature attribution.

Artifacts: `tests/test_seed_327.py`, `eval_327.py`, `EVAL_327.json`; SID metrics records under
`results/stage2_RQ-VAE/TIGER_2018_sib{S,C}2_rq/stage2_metrics/`.
