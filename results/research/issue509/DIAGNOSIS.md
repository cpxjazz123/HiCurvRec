# Issue #509 diagnosis — why the first-generation single-curvature route failed

## Observation (evidence, not cause)

| run | mechanism | occupancy | L3 collision | `l1_hard_er` | audit loss | audit swap Δ | R@10 |
|---|---|---|---|---|---|---|---|
| `graphm3` (R2 197) | Euclidean triangle-motif readout | `239/256/256` | `0.07126` | `13.436` | `0.045208` | `+6.31e-5` | `0.099629` |
| #507 (`graphm3_curv2`, R2 214) | per-level κ-Stereographic VQ + geodesic readout | `218/256/256` | `0.08647` | `10.653` | `0.004807` | `-1.74e-6` | `0.093573` |

Both runs use the same frozen #488 triangle target (`25cc820c…`), the same
24,772 test rows and the same four-card recipe. The repaired curvature run
(58 tests, 3 mutations, Stage4 PASS) is a faithful implementation, so the gap
is not an artifact of the four audited defects.

## Candidate root causes

| id | cause | supporting measurement | status |
|---|---|---|---|
| H45/H47 | the four #505 defects were real but geometry is net-negative | #507: +81 hits after repair, still −150 vs `graphm3` | inherited |
| H48 | driving the **VQ code assignment** by absolute manifold distance lets curvature distort the codebooks: codes whose centers have smaller norm than samples shift the metric, L1 occupancy drops `239→218`, hard ER `13.44→10.65`, collision `0.0713→0.0865` | #507 stage2 metrics vs `graphm3` stage2 metrics (`stage2_metrics/*.json`) | UNTESTED |
| H49 | feeding standardized heavy-tailed motif coordinates (max radius `53.7`) into unbounded `sinh` and into absolute VQ distances blows up `s_iso_graph=1.15e13` and flattens the swap response (`−1.74e-6`) | #507 `graphcoord_head.json`, `RUN_LOG.md` domain note | SUPPORTED |
| H50 | a scale-invariant **relative** geometry (pair distances only) with bounded domains (radial `tanh` compression, curvature in `(0, 0.25)`) can align the readout to the motif without touching the Euclidean VQ, and beat `graphm3` | mechanism design; needs run | UNTESTED |
| H51 (null) | the relational term adds nothing over pointwise coordinate regression; any gain/loss is run noise | #507 audit loss was *lower* while swap Δ was negative | UNTESTED |

## Which cause the new mechanism targets

H48 is fixed **structurally**: the 3-level Euclidean residual VQ, KMeans
initialization and the public STE path `q1+q2+q3` are copied byte-for-byte from
`graphm3`; the manifold lives only in the readout head and its loss, so code
assignment cannot be distorted by curvature.

H49 is fixed **structurally**: all factor points pass a bounded radial
compression `φ(u)=R_max·tanh(‖u‖/R_max)·u/(‖u‖+ε)` and curvatures are bounded
`c_±=0.25·sigmoid(α)`; the motif target is log-radially compressed; every norm
is `safe_norm`.

H50/H51 are the testable predictions: the product gate/curvatures must adapt to
the motif geometry and the relational term must recover hits versus `graphm3`,
otherwise the null H51 stands.

## Competing explanations for the target itself

The target is frozen and shared with `graphm3`, so target identity cannot
explain a difference. The only remaining degrees of freedom are (a) the readout
parameterization, (b) the loss geometry. The new candidate changes both
(shared linear head + product manifold + relational distillation) while
holding data, budget, seed and schedule fixed; a difference is therefore
attributable to the readout geometry, and its sign answers H50 vs H51.

## Six pre-training answers

1. **Problem**: the first-generation absolute single-curvature readout loses
   150 hits versus the same motif in Euclidean space while degrading codebook
   occupancy.
2. **Evidence**: paired stage2 metrics of `graphm3` vs #507 (occupancy, ER,
   collision), and the #507 `s_iso_graph` explosion with negative swap delta.
3. **Why the new mechanism acts on it**: it removes manifold geometry from the
   VQ metric (H48) and bounds the geometry domain (H49), while aligning only
   scale-free pairwise distances to a compressed target.
4. **Substantive difference from #505/#507**: different coupling (readout-only,
   product H×E×S, relational instead of absolute/pointwise-only), bounded
   curvature and bounded radii, exact scale invariance; the VQ stack is the
   unmodified Euclidean `graphm3` stack.
5. **Judgment**: gate weights over training (`w_H,w_E,w_S`), curvature
   `(c_-,c_+)`, `rel_audit_loss`/`rel_audit_swap_delta`, SID occupancy/ER/
   collision, and paired R@10 versus `graphm3` on the same 24,772 rows.
6. **Knowledge if it fails**: separates "geometry is wrong" from "geometry must
   enter the quantizer" and quantifies whether scale-free relative alignment
   helps at all; a negative result retires readout-only curvature for this
   target instead of re-tuning it.
