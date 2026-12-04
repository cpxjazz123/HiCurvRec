# Issue #631 diagnosis (RoleScaleDualKernelRQ -> graphm3)

## Result
- Stage2 `final_collision=0.077605`; SID gate pass, no warnings (quant_error 0.0616, effective_rank 4.43).
- Stage3 `2,363 / 24,772`, `R@10=0.0953900`; gate B `2,468` **FAIL** by 105.
- vs #488 `-105`; vs #579 `-3`; vs #622 `+106`.
- L3 first-loss `1,183` vs #579 `1,319`: the sharp `(Q10,Q25)` sphere kernel repairs 136 L3 failures on graphm3 as predicted.
- But full-SID first-loss rises to `981` (vs #579 `845`), consuming the L3 gain; total is 3 hits below #579.

## Interpretation
The role-scale mechanism transfers: L3 repair is real on both motifs (#629 `-122`, #631 `-136`). The failure is downstream: a narrow sphere kernel over-concentrates complete four-code paths on graphm3, so full-SID survival drops. Sharpening the L3 kernel is necessary but not sufficient for gate B; full-SID preservation must be handled separately.
