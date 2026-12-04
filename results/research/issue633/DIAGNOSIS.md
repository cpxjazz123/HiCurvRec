# Issue #633 diagnosis (DoGSphDualKernelRQ, graphwedge)

## Result
- Stage2 `final_collision=0.035981`; SID gate pass with warnings (quant_error 0.132, effective_rank 11.53).
- Stage3 `2,546 / 24,772`, `R@10=0.1027773`; gate A `2,481` **PASS** by 65.
- vs #501 `+95`; vs #612 `+35`; vs #579 `-64`; vs #604 `-65`.
- DoG shell removes the `d=0` spike (`kernel_sph(0)=1.0`) and keeps a finite shell peak; L3 first-loss `1,275` vs #579 `1,386` improves 111.
- Full-SID first-loss is `820` vs #579 `714`: the anti-collapse shell does not eliminate the fourth-code loss; it trades L3 for full-SID much like #629.

## Interpretation
The band-pass kernel behaves as designed (`dog_psi(0)=0`, peak normalized to `1+beta`), but complete-SID survival remains the bottleneck. DoG improves on the Euclidean and #612 baselines, yet is 64 hits below #579. The collision collapse is not removable by reshaping only the sphere kernel's radial profile.
