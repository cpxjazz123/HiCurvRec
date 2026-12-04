# Issue #626 verdict

`PASS (gate A)`: after removing the duplicate `beta` in the shared Gaussian exponent, `BoundedDualKernelRQ v2` reaches `2,550` hits (`R@10=0.1029388`), clearing gate A by 69 and improving `+63` over the defective #624. The kernel now behaves as designed (`hyp_min=0.4010`, weight mean `0.7603`), confirming the audit's root cause. It still trails the unbounded `#579` by 60 hits, so the bounded linear floor itself is not superior to the unbounded exponential; the defect fix only recovers the intended form.

- Stage2 collision `0.031647`; SID gate pass with quant_error `0.127`, effective_rank `10.80` (warnings).
- Paired: #501 `+99`, #612 `+39`, #624 `+63`, #579 `-60`, #604 `-61`.
- Stage4 PASS; R2 `r2:genrec/327/`.
