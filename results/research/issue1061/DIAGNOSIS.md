# Issue #1061 diagnosis and pre-run admission

## Inherited failure

#1059 v24 recip pilot: full hits 1,953 vs Phase 1 2,136; L1 survived 9,957 vs
11,604 (-1,647); L2|L1 and L3|L2 were slightly better. The loss is therefore
concentrated at the first level, not in refinement conditioning.

## Competing explanations

| id | explanation | status before this run | evidence |
|---|---|---|---|
| H1 | v24's global edge multiplier perturbs the diffusion geometry enough to lose L1 survivors. | SUPPORTED | #1059 `LAYER_DIAGNOSIS.md`; L1 -1,647 |
| H2 | Keeping local edges at K=1 while changing only long-range edges recovers L1 without losing v24's L2/L3 gains. | UNTESTED | #1060 zero/local tests; this run |
| H3 | The v25 target differs from v24 by more than the kernel because the motif target builder changed; any gain/loss could be target support, not edge curvature. | UNTESTED | v24 target `2fe9e65b...`; v25 target `756db7cd...`; EDGE_WEIGHT evidence |
| H0 | The transform is too weak/misaligned; no difference beyond numerical noise. | UNTESTED | null explanation |

H2 is distinguishable from H3 by the layer pattern and by the exact edge-weight
identity: v25 preserves local edges at exactly 1 and changes 40.1% of edges,
versus v24 changing every edge with a weaker global multiplier.

## Six pre-training questions

1. **Problem:** does v25's two-scale edge weight recover the L1 survivors lost by
   v24 while retaining its L2/L3 conditioning?
2. **Evidence:** #1059 shows the v24 loss is L1-dominated; #1060 makes the local
   class exactly invariant and keeps the long-range kernel bounded/positive.
3. **Mechanism:** the v25 builder multiplies only long-range motif edges by the
   curvature kernel before the frozen diffusion/SVD target; local edges retain
   weight 1 and `g=0` returns the Phase 1 target bitwise.
4. **Difference:** v24 multiplied every edge; v25 leaves 59.9% of edges
   (138,154/230,728) untouched and confines the curvature signal to 92,574
   long-range edges.
5. **Metric:** full hits@10 > 2,136; L1 survived recovering toward/above 11,604;
   L2|L1 and L3|L2 not significantly below v24.
6. **Knowledge if it fails:** distinguishes "global edge multiplier harms L1"
   from "any curvature-derived target change harms L1"; a negative result stops
   this line and supplies the next implementation issue's diagnosis.

## Numerical note

The in-training target digest is `756db7cd...` while a fresh rebuild of the same
snapshot gives `e676d3cb...`; the raw arrays differ by <=5.8e-11 and coords by
<=1.2e-07 (SVD/BLAS round-off). The run uses the in-training target npz; the
digest difference is numerical, not a mechanism change.
