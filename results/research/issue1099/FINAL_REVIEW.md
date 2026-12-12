# Edge-weight direction — final termination review (Issue #1099)

Scope: curvature edge-weight direction on the frozen recip k64 single-card
protocol.  This is a documentation/stop review; no Stage2/SID/Stage3/Stage4/R2
and no code change.

## Final family table

| version | mechanism | full | vs Phase 1 | status |
|---|---|---:|---:|---|
| v24 | single-hop curvature edge weight | 1,953 | -183 | negative |
| v25 | two-scale curvature edge weight | 2,028 | -108 | negative |
| v26 | L1-preserving curvature edge weight | 2,072 | -64 | negative |
| v38 | curvature-gated two-hop diffusion | 2,096 | -40 | negative |
| v39 | node curvature potential | 1,888 | -248 | negative |
| v36 | L1 prior + L3 codebook bias | 2,142 | +6 | reference only, outside edge-weight |
| v37 | L1 strength 0.05 | not run | — | paused parameter variant |
| m4-v1/v2 | cross-motif recipe | 1,970/1,957 | -51/-64 | negative, m4 stopped |

**Valid edge-weight positives: 0/5.  The family is closed.**

## v39 causal note

`K_ij=exp(-(|c_i|+|c_j|))` was intended as a node-factor diagonal scaling.
The node scalar range is -14.59..+5.36, so K spans 4.44e-13..0.9485 (13 orders
of magnitude): high-|c| nodes lose almost all edges, changing graph
connectivity/degree far more than a local reweighting.  L1 first-loss rose
1,114; L2/L3/full fell.  The +0.063 L3|L2 conditional gain cannot compensate.

H16 (L1 loss <=100 / full positive) REFUTED.
H17 (node-factor reduces L1 drift) REFUTED.
H18 (any edge-weight structure harmful) SUPPORTED.

## Decision

1. Permanently stop the curvature edge-weight family (single-hop, two-scale,
   L1-preserving, two-hop, node-potential, codebook-bias variants).
2. No new gain/gamma/L1-strength/top-k/schedule/hop/threshold/weight scans.
3. 5/5 paused.  The next version must be a different high-level hypothesis and
   must repeat first-stage implementation + white-box review.
4. Candidate directions are recorded only, not implemented: Stage2 inter-level
   coupling, graph construction/directed graph, L1 capacity/hierarchy
   reassignment, target structure.  None may be an old-component recombination.
5. If no non-parameter high-level hypothesis is available, terminate the 5/5
   campaign and archive; do not advance by another parameter.

## Evidence hygiene

The copied `results/research/issue1098/make_stage3_evidence.py` had an `issue`
field of 1094; it was corrected to 1098 and the evidence regenerated.  Metrics,
variant, run_dir and layer_hits were unaffected; no rerun was performed.

## Evidence

- `results/research/issue1098/REPORT.md`
- `results/research/issue1098/DIAGNOSIS_RESULT.md`
- `results/research/issue1098/STAGE3_COMPARISON.json`
- `results/research/issue1098/STAGE2_EVIDENCE.json`
- `results/research/issue1095/FAMILY_REVIEW.md`
