# Issue #545 diagnosis — the 32-d Euclidean truncation, not another RQ operator

## Observed facts (16 generations, one formal run each, 24,772 test rows)
| family | arms | hits | what changed |
|---|---|---:|---|
| RQ operators on the frozen Euclidean target | VQ, decoder, encoder, readout, composition (#488–#542, 15 mechanisms) | 2,009–2,383 | network above a fixed target |
| Euclidean target-space substitution | #378 base 2,093 → graphrecip 2,132 → graphffl 2,304 → graphm4 2,306 → graphwedge 2,451 → graphm3 2,468 → R2 163 2,550 | 2,093–2,550 | the 32-d diffusion-coordinate target itself |
| latest operator | #542 GyroComposeRQ | 2,312 | code composition on a fixed target |

`#542` had zero implementation defects (49 tests, four-rank smoke, `export_check differing_items=0`,
Stage4 PASS) and still lost `156` hits to graphm3: L2 first failures `8,581` vs `8,104`
(`L2|L1 0.3323` vs `0.3517`). The RQ-operator family has not crossed the graphm3 line in 15 tries,
while simply changing the target coordinate space moved the same pristine Euclidean RQ-VAE from
2,093 to 2,468. This is the empirical basis for attacking the target, not another operator.

## Competing candidate root causes
| id | candidate | supporting evidence | against | status |
|---|---|---|---|---|
| RC1 | The 32-d **Euclidean** truncation `U Σ` of the full-rank motif diffusion `G = S + 0.5 S²` crowds the full-spectrum diffusion distances; the target itself is geometrically distorted, so L2/L3 fine structure is unlearnable. | graphm3 uses rank-32 SVD of a `9922×9922`, rank-in-the-thousands `G`; graphm3 `audit_loss` is `0.0713` and `L3|L2 = 0.7360`; target-space changes dominate the recall table above. | No direct measurement yet of held-out full-spectrum distortion vs the 32-d target; correlation with recall could be coincidental. | UNTESTED (this round measures it) |
| RC2 | The bottleneck is the **quantizer** (3×256 codes of dim 32, Sinkhorn L3), not the target geometry; every target above 2,300 is equivalent after quantization. | All recent arms sit inside a ±160-hit band; collision rates 0.07–0.08. | Changing only the target moved recall by +475 hits (2,093→2,468) and +82 more at R2 163, which the quantizer alone cannot explain. | UNTESTED |
| RC3 | The loss is in **Stage3 transfer** (3-level beam, item-name mapping), so a better target cannot show up without changing Stage3. | Stage3 is frozen and identical in every arm. | It is identical in every arm, so it cannot explain between-arm differences. | REFUTED as an explanation of between-arm movement |

## Low-cost validation used here
- Reuse the frozen `G`, `Y⁰ = standardize(SVD₃₂(G))` and the graphm3 statistics (`results/research/issue488/`);
  no retraining of any baseline, no new public asset.
- Measure the exact full-spectrum distance `d_diff(u,v)` for a deterministic, held-out pair bank and
  compare it with (a) the frozen SVD32 target, (b) a c=0 stress refinement, (c) the adaptive-curvature
  embedding. This directly tests RC1 without a Stage2 run.
- Downstream, the same RQ-VAE and Stage3 protocol isolate whether any geometric gain transfers.

## Six pre-training questions (answers frozen before Stage2)
1. **Which concrete problem?** The fixed Euclidean 32-d target under-preserves the full-spectrum
   motif-diffusion distances; L2/L3 first failures remain the dominant loss (`graphm3` L2 8,104,
   L3 1,161).
2. **Why is it the cause of the last failure?** #542 changed only the code composition and left the
   target untouched; the target's own distortion is the only measured variable that has moved recall
   across families (2,093→2,468→2,550), while 15 operator mechanisms stayed flat.
3. **How does the new mechanism act on it?** It replaces the linear Euclidean truncation with a
   4×8 constant-curvature product-manifold embedding fitted to the *exact* full-spectrum distances,
   so the target fed to the readout has strictly lower held-out distortion (gate below).
4. **Substantive difference from failed mechanisms?** Those bent the network/quantizer above a fixed
   target; this changes the target geometry itself, the only family with measured between-arm gains.
5. **Which metric decides?** Offline gate: `max|c*| > 0.02` and strictly lower held-out log/relative
   distortion than both SVD32 and c=0; formal decision: Stage3 hits `> 2,468`.
6. **If it fails, what is learned?** Whether a measurable reduction of target distortion transfers to
   SID recall, i.e. whether the binding constraint is target geometry (RC1) or the quantizer/Stage3
   (RC2) — a binary that the next round can build on either way.
