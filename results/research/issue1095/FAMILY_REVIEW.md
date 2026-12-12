# Edge-weight family review (Issue #1095)

Scope: current pure-manifold curvature edge-weight direction on the frozen
recip k64 single-card protocol.  This is a documentation-only review; no
Stage2/SID/Stage3/Stage4/R2 and no code change.

## Results

| version | mechanism | full | vs Phase 1 | layer status | evidence |
|---|---|---:|---:|---|---|
| v24 | single-hop curvature edge weight | 1,953 | -183 | L1 9,957 (-1,647), L2 3,229, L3 2,515 | `results/research/issue1059/VERDICT.md` |
| v25 | two-scale curvature edge weight | 2,028 | -108 | — | `results/research/issue1063/REPORT.md` |
| v26 | L1-preserving curvature edge weight | 2,072 | -64 | L1 12,290, L3\\|L2 0.6444 | `results/research/issue1063/LAYER_DIAGNOSIS.md` |
| v38 | curvature-gated two-hop diffusion | 2,096 | -40 | L1 11,408, L2 3,623, L3 2,685, L3\\|L2 0.7411 | `results/research/issue1094/VERDICT.md` |
| v36 | L1 prior + L3 codebook bias | 2,142 | +6 | L1 13,141, L2 4,723, L3 3,101 | `results/research/issue1085/VERDICT.md` |
| m4-v1 | same recipe cross-motif | 1,970 | -51 | L1 11,667, L2 3,615, L3 2,473 | `results/research/issue1087/VERDICT.md` |
| m4-v2 | L3 residual cross-motif | 1,957 | -64 | L1 10,620, L2 3,345, L3 2,497 | `results/research/issue1090/VERDICT.md` |
| v37 | L1 strength 0.05 | not run | — | paused parameter variant | issue #1092 |

## Findings

1. No pure-manifold curvature edge-weight mechanism has produced a valid
   positive: v24/v25/v26/v38 are all negative; best two-hop full is 2,096
   (-40) and best single-hop is 2,072 (-64).
2. v38's two-hop graph is active (W2 added 101,352 edges; W' 108,508; max 1,
   positive/symmetric/zero-diagonal), but it reduces every layer: L1 -196,
   L2 -109, L3 -103, full -40.
3. v36's +6 is a codebook-bias weak positive, not an edge-weight result, and
   does not belong to this family.
4. v37 is a pure L1-strength parameter variant and is not valid evidence for
   continuing the family.
5. m4-v1/v2 both negative; m4 line stopped.

## Decision

**Stop the current curvature edge-weight family** (single-hop, two-scale,
two-hop, and L1/L3 codebook-bias variants).  Do not create edge-weight
parameter/structure variants (gain, lambda3, L1 strength, gamma, top-k,
schedule, two/three-hop scans).  A new high-level hypothesis requires a new
first-stage implementation and white-box review.

Current edge-weight direction valid positives: **0/5**.
