# Issue #553 diagnosis — CurvDiffM4 migration (phase two, station 2/3)

## Phenomenon
#551 migrated #550's zero-hand-change `CurvDiff` to the triangle motif `graphm3` and
produced Stage3 `2,289` hits vs the graphm3 baseline `2,468` (`-179`), while the
target-side audit showed the adaptive curvature *raw* distortion beating `c=0`
(`0.006968 < 0.008304`) but the isotropic frame losing (`0.078508 > 0.009818`).
#550 on the wedge motif produced `2,453` vs `2,451` (`+2`) with mixed curvature
`[-0.3187,+0.6222,+0.6609,+0.6451]`.

## Candidate root causes (competing)
| id | explanation | evidence | status |
|---|---|---|---|
| H13 | The #551 loss is target-geometry-specific: graphm3 has very low Euclidean held-out distortion, so the isotropic frame has no curvature headroom; graphm4 (audit_loss ~0.0816, 98.3169% coverage) has more headroom and may transfer. | #551 `curvdiff_stats.json`: raw adaptive 0.006968 vs c0 0.008304; isotropic 0.078508 vs c0 0.009818. #495 graphm4 baseline audit_loss 0.0816. | UNTESTED |
| H14 | The #550 wedge gain was motif-specific; the zero-hand-change mechanism is neutral/negative on any other target, including graphm4. | #551 Stage3 -179; #550 +2 only on wedge. | UNTESTED |
| H15 | The #551 negative is an implementation/identity defect (wrong target, motif call, or gradient path), not a scientific result. | #551 white-box audit reports 57 tests + gradcheck + Stage4 PASS and a 9-line diff vs #550; still re-checked here. | UNTESTED |

## Low-cost verification before Stage2
1. Build the real graphm4 target from `graphm4.motif_matrix` (no SVD of a different graph)
   and inspect coverage, `c*`, raw/isotropic held-out distortion against `c=0` and `SVD_32`.
2. Verify `curvdiff.py` differs from #550 only in the motif import, target identity and
   matrix-call arity; gradcheck all three curvature branches; run the real graphm4 DDP smoke.
3. If graphm4's adaptive isotropic frame also fails against `c=0`, H13's mechanism is
   weakened before spending Stage2; the formal verdict still uses Stage3 (single run).

## Six pre-training questions
1. **Problem**: does #550's zero-hand-change CurvDiff transfer to a second, higher-Euclidean-
   distortion motif (4-ring `graphm4`), or was #551's loss caused by low target headroom?
2. **Evidence**: #551 raw adaptive < c=0 but isotropic > c=0; graphm3 coverage `0.7914`,
   graphm4 coverage `0.983169`; graphm4 Euclidean audit_loss `0.0816`.
3. **Mechanism**: the same all-autograd `sqrt(|c|)`, `exp -> Möbius -> log` product manifold
   is fit to the graphm4 2-hop motif diffusion; higher Euclidean distortion leaves more
   room for a non-zero curvature fit to change Stage3 code geometry.
4. **Substantive difference vs prior**: different motif (4-ring vs triangle) and target
   coverage (98.3169% vs 79.1373%); constants, geometry, optimizer and seeds are identical;
   no tuning is allowed.
5. **Decision metric**: Stage3 `test_R@10` hits vs graphm4 `2,306`; secondary: `c*`, three-way
   raw/isotropic audit, L1/L2/L3/4th first-failure decomposition and paired row swaps.
6. **Knowledge if it fails**: establishes a cross-motif transfer boundary for the #550
   mechanism (high- vs low-Euclidean-distortion targets) and updates H13/H14; no retuning,
   no second seed.

## Not yet resolved
Whether the graphm4 target's isotropic frame preserves the raw curvature gain; the target
build below is the first measurement.
