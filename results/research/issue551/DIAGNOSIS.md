# Issue #551 diagnosis — does the fixed CurvDiff generalise to the closed triangle motif?

## Observed facts
- #550 (wedge, open-tree motif) is zero-defect after the 3 #545 fixes; raw held-out adaptive
  `0.004835` < c=0 `0.008128` < SVD32 `0.047605`; Stage3 `2,453` (+2 vs graphwedge), with a large
  `L3|L2 0.8644` and a raw-vs-isotropic caveat.
- graphm3 (triangle motif) has a much smaller Euclidean residual (`audit_loss 0.0452` vs wedge
  `0.2122`); its Euclidean baseline is `2,468`. The buggy #545 graphm3 target was `2,259`.

## Competing explanations
| id | explanation | evidence | status |
|---|---|---|---|
| RC1 | The fixed CurvDiff generalises: the same mechanism on graphm3 beats 2,468. | #550's raw adaptive < c=0; the mechanism is motif-agnostic. | UNTESTED |
| RC2 | graphm3 has little Euclidean distortion headroom, so curvature can at best match the baseline. | `audit_loss 0.0452` vs wedge `0.2122`; #545 graphm3 lost 209. | UNTESTED |
| RC3 | The isotropic Euclidean transfer remains the binding limit, as in #550; the graphm3 arm is near the baseline regardless of curvature. | #550 Stage3 +2 only, despite a 40% raw distortion gain. | UNTESTED |

## Six pre-training answers
1. Problem: whether the fixed mechanism is universal across motif topology, not another graphm3 tweak.
2. Evidence: #550's implementation is verified; graphm3's low Euclidean distortion is the contrasting regime.
3. Mechanism: identical `curvdiff.py` math/constants, only `GM3.motif_matrix` and the Y0 target change.
4. Difference: the only change is the motif source; no tuning, no sign prior.
5. Metric: gradcheck/audits, then Stage3 hits `> 2,468`.
6. If it fails: separates "mechanism not universal" from "graphm3 lacks headroom", and records the
   cross-motif curvature difference.
