# Diagnosis and degenerate-subspace statistics

Phase 4 stopped at recip (1,786 vs Phase 1 2,136). Its top-8 energy is only 0.280,
so the top-8 split still perturbs ~72% of the target. Phase 5 instead protects the
near-degenerate subspace defined by a fixed relative-gap rule (`REL_GAP_TOL=0.01`).

## Per-motif statistics

| motif | degenerate dim | separated dim | degen energy | groups (size>1) | Procrustes vs Phase 1 | vs v23 | tk_gain | fallback |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| wedge | 21 | 11 | 0.4093 | 2,3,3,10,3 | 0.7521 | 0.6974 | 0.405094 | 0 |
| m4 | 19 | 13 | 0.3081 | 4,2,2,2,2,2,2,3 | 0.4340 | 0.4334 | 0.116375 | 1 |
| m3 | 23 | 9 | 0.6592 | 4,2,5,2,4,3,3 | 0.3573 | 0.4008 | 0.160922 | 0 |
| recip | 30 | 2 | 0.9229 | 2,4,22,2 | 0.1981 | 0.2117 | 0.468278 | 0 |
| ffl | 23 | 9 | 0.6941 | 3,3,5,2,2,4,2 | 1.3698 | 0.0950 | 0.198030 | 549 |

- recip's gap grouping yields **30** near-degenerate directions (2+4+22+2),
  close to the expected ~28. The extra pair is the smallest two singular values,
  which the fixed rule also merges; this is recorded, not tuned away.
- Consequently only **2** recip directions receive the kernel and 92.3% of the
  spectral energy is protected. The mechanism is close to identity there, which is
  an explicit risk for the second segment.

`g=0` is bitwise equal to Phase 1 for all five (`4f60717c…`, `b361d940…`,
`48869ef8…`, `49c1d01c…`, `930bd747…`).
