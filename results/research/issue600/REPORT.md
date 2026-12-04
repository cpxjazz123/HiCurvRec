# Issue #600 report — RQ2 five-motif geometry

The two new offline runs use the same protocol as `#550/#551/#553`: 3000 steps, 131072 pairs,
0.2 held-out, rank 32, four 8-d blocks, zero curvature initialization, same optimizer and
isotropic output. The only implementation diff is the motif import and the five-tuple unpack.

## Unified RQ2 table

| 模体 | 覆盖 | 有效点 | Audit Loss | c1..c4 | SVD log/rel | c=0 log/rel | adaptive log/rel | vs c=0 log | iso adaptive log/rel |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 开放分叉 wedge (#550) | 0.9991 | 9913 | 0.223158 | -0.3187, 0.6222, 0.6609, 0.6451 | 0.047605 / 0.3399 | 0.008128 / 0.0967 | 0.004835 / 0.0702 | +40.51% | 0.042330 / 0.3329 |
| 三角闭合 triangle (#551) | 0.7914 | 7852 | 0.048826 | 0.5917, 0.5433, 0.5109, 0.3813 | 0.177669 / 1.2244 | 0.008304 / 0.1005 | 0.006968 / 0.0903 | +16.09% | 0.078508 / 1.2149 |
| 四节点环形 4-cycle (#553) | 0.9832 | 9755 | 0.091174 | 0.0604, 0.3088, 0.0694, 0.5151 | 0.071262 / 0.5222 | 0.007627 / 0.0916 | 0.006740 / 0.0893 | +11.64% | 0.056029 / 0.5758 |
| 有向传递 FFL (#498/#600) | 0.7490 | 7432 | 0.043963 | 0.6000, 0.3752, 0.6018, 0.2942 | 0.191906 / 1.3297 | 0.007487 / 0.0943 | 0.006005 / 0.0820 | +19.80% | 0.065048 / 1.0384 |
| 双向连接 reciprocal (#500/#600) | 0.2068 | 2052 | 0.061265 | 0.5782, 0.4235, 0.6730, 0.5042 | 0.254862 / 1.1057 | 0.005903 / 0.0746 | 0.006524 / 0.0763 | -10.52% | 0.111573 / 1.3412 |

## New runs

- FFL: valid 7432 / masked 2490, coverage 0.7490; 131061 pairs (104849 train, 26212 held-out);
  143.9 s. Curvatures remain positive and nonzero. Adaptive raw log distortion `0.006005` vs
  c=0 `0.007487` and SVD32 `0.191906`; the isotropic adaptive value is worse than c=0 but still
  far better than SVD32.
- Reciprocal: valid 2052 / masked 3870, coverage 0.2068; 119759 pairs (95807/23952); 143.9 s.
  Adaptive raw log distortion `0.006524` is slightly worse than c=0 `0.005903`; isotropic
  adaptive is also worse. This is recorded as a negative result, not filtered.

## Scientific reading

Adaptive curvature improves the raw distortion over c=0 for FFL (+19.8%) and the three earlier
motifs, but not for reciprocal (-10.5%). Isotropic conversion can reverse the ordering
(reciprocal adaptive relative error exceeds SVD32), so the offline geometry gain cannot be read
as a recommendation gain or as an intrinsic network curvature. The five-motif spread confirms
that motif shape and reciprocal coverage change the geometry substantially.
