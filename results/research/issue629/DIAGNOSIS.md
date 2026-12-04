# Issue #629 diagnosis (RoleScaleDualKernelRQ, graphwedge)

## Result
- Stage2 `final_collision=0.040012`; SID gate pass with warnings (quant_error 0.137, effective_rank 11.98).
- Stage3 `2,509 / 24,772`, `R@10=0.1012837`; gate A `2,481` **PASS** by 28.
- vs #501 `+58`; vs #612 `-2`; vs #579 `-101`; vs #604 `-102`.
- L3 first-loss `1,264` vs #579 `1,386`: the sharpened `(Q10,Q25)` sphere kernel repairs 122 L3 failures as hypothesized.
- But full-SID first-loss rises to `827` (vs #579 `714`), which consumes the L3 gain; L2 `7,852` is also below #579.

## Root cause answer
Sharper positive-curvature bandwidth does target L3: the sharp kernel puts the cohesion peak only on the closest 10-25% of positive edges, and L3 first-loss drops by 122. The cost moves to full-SID: the narrower enhancement fails to preserve enough complete four-code paths, so total hits fall 101 below #579. The role-scale direction is correct for L3 but not sufficient for overall recall.
