# Issue #600 verdict — FFL and reciprocal RQ2 geometry

## Completed
Both motifs were run with the frozen CurvDiff protocol and the original motif matrices. The
implementation diff against `#553` is exactly the motif import and five-tuple unpack; no
hyperparameter, step, pair, holdout or regularization change.

## Outcome
FFL: adaptive raw log distortion `0.006005` beats c=0 `0.007487` and SVD32 `0.191906`.
Reciprocal: adaptive raw `0.006524` is worse than c=0 `0.005903` and SVD32 `0.254862`;
the negative result stands. Audit Loss was recovered from the bound Stage2 graph audit:
FFL `0.043963`, reciprocal `0.061265`.

## Five-motif comparison
The unified table is in `FIVE_MOTIF_TABLE.md` / `REPORT.md`; it includes coverage, effective
nodes, Audit Loss, four curvatures, raw and isotropic log distortion, relative error and
Spearman for all five motifs.

## Scientific judgment
Curvature differentiation is not uniformly beneficial. Three motifs improve over c=0 in raw
distortion; reciprocal does not. Isotropic conversion can change the ordering. Offline geometry
is not a recommendation metric and not an intrinsic whole-network sectional curvature.

## Closing
1. Both migrations implemented and executed: yes.
2. Tests: `3 passed` (`results/research/issue600/tests`).
3. No Stage2/3/T5 retraining; no frozen baseline/infra/asset modification.
4. Five-motif table and evidence written.
5. No executable work remains.

Evidence: `curvdiff_stats_ffl.json`, `curvdiff_stats_recip.json`, `motif_summary.json`,
`FIVE_MOTIF_TABLE.md`, `REPORT.md`, `PROVENANCE.json`, logs `ffl.log` / `recip.log`.
