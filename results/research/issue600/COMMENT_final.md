## #600 completed — FFL and reciprocal RQ2 geometry

Both offline migrations use the frozen `#550` CurvDiff protocol; the only implementation diff is
the motif import and five-tuple unpack. No Stage2/3/T5 retraining.

| motif | coverage | valid | audit loss | adaptive raw log/rel | c=0 log/rel | SVD32 log/rel |
|---|---:|---:|---:|---:|---:|---:|
| FFL | 0.7490 | 7,432 | 0.043963 | 0.006005 / 0.0820 | 0.007487 / 0.0943 | 0.191906 / 1.3297 |
| reciprocal | 0.2068 | 2,052 | 0.061265 | 0.006524 / 0.0763 | 0.005903 / 0.0746 | 0.254862 / 1.1057 |

The unified five-motif table includes raw/isotropic log distortion, relative error, Spearman and
curvatures. Adaptive curvature improves over c=0 for FFL (+19.8%) and the three prior motifs, but
not for reciprocal (-10.5%); the negative result is retained. Offline geometry is not a
recommendation metric.

Tests: `3 passed`. Evidence: `REPORT.md`, `FIVE_MOTIF_TABLE.md`, `PROVENANCE.json`,
`curvdiff_stats_{ffl,recip}.json`.
