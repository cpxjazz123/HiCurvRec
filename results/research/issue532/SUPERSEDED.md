# Issue #532 superseded

Audit (issue #533) found that `CurvSpecHead.head` was never called and
`edge_geodesic_sq` hardcoded c=0. The stage-2 SID `c0494084...` and the stage-3 run
(pid 2559536) are invalid; the stage-3 run was stopped.

The corrected implementation, full rerun, Stage4 audit and R2 archive are in
`results/research/issue533/` (tree `TIGER_2018_graphm3_curvspec2_rq`, R2 `231`,
2,166 hits). This issue is closed as superseded, not as a mechanism result.
