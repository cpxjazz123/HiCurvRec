# Issue #665 diagnosis — FFL transplant

## Observed phenomenon to explain

The v2 kernel is not uniformly beneficial across motifs:
- gate A (`graphwedge`): #647 = 2,578 hits;
- m3 (`graphm3`): #648 = 2,301 hits, below its frozen baseline 2,468;
- m4 (`graphm4`): #663 = 2,404 hits, above its frozen baseline 2,306 (+98).

The question is whether the same v2 mechanism, copied without a mechanism or hyperparameter edit, transfers to the directed-FFL motif.

## Candidate root causes / explanations

| ID | Explanation | Prediction |
|---|---|---|
| H1 | The v2 kernel's gain is motif-dependent; the m4 gain is a property of the 4-ring target, not a universal effect. | FFL ≤ 2,304 (or no gain). |
| H2 | The v2 kernel has a motif-independent effect; the m3 negative result was caused by a target-builder mismatch or a motif-specific degeneracy, not by curvature. | FFL > 2,304 after exact β=0 equivalence is proved. |
| H3 | Implementation/equivalence failure: the FFL target is not the frozen `graphffl.build_arrays` at β=0, so any recall number is not attributable to the mechanism. | β=0 arrays differ; all Stage3 conclusions invalid until fixed. |

H3 is a null/gate hypothesis and is tested before training. H1 and H2 are the two substantive competing predictions. There is no new mechanism to design in this round: the issue explicitly requires zero mechanism/hyperparameter edits.

## Low-cost evidence before training

- `graphffl.build_arrays` is the frozen target builder; its motif adjacency is `A_FFL = W_FFL + W_FFL^T` (symmetric by construction).
- `#600` already calibrated the FFL geometry with the same CurvDiff protocol (curvatures `[0.6000, 0.3752, 0.6018, 0.2942]`, coverage `0.7490`), so no re-calibration is needed.
- β=0 equivalence is checked array-by-array on the real 9,922-item graph; this is the decisive H3 measurement.

## Six pre-training questions

1. **What exact problem is solved?** Whether the accepted v2 mechanism generalizes to the directed-FFL motif, not whether a new mechanism can be invented.
2. **What evidence says this is the relevant cause?** m4 +98 vs m3 −167 shows motif dependence is the only untested axis; the code path is identical.
3. **Why can the mechanism act on it?** The FFL target already uses a symmetric motif adjacency; the v2 kernel modifies edge weights through curvature-scaled geodesic distances and Jaccard damping, which changes the spectral diffusion coordinates.
4. **What is materially different from the prior run?** Only the motif target and its FFL calibration; the kernel formula, constants, and readout are unchanged.
5. **Which metric decides?** Stage3 `test_R@10` on the same 24,772 test rows; ≥2,304 is not worse, >2,304 is a positive gain.
6. **What knowledge is gained if it fails?** Whether the m4 gain is motif-specific, which directly answers the stage-two universality question.

## Verdict conditions

- H3 must be REFUTED (β=0 equal) before Stage2.
- H1 vs H2 resolved by the Stage3 hit count; a negative result is a valid COMPLETED outcome, not a reason to tune or rerun.
